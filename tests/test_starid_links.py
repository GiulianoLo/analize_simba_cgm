"""histories.links (star-ID tree links, G1) and histories.mergers.starid_mergers (G2), on a toy run.

Toy run, snapshots 99-102 (star ParticleIDs in brackets, stellar mass after the colon):

    99   A[0-99]:100    B[100-149]:50   C[200-209]:10
    100  A[0-99]:100    B[100-129]:30   C[200-209]:10   D[300-339]:40      (B stripped)
    101  C+3 of D:12    A+B[0-129]:130  D[303-339]:37                       (B merges into A; order shuffled)
    102  AB+C:145       D:37                                                (C merges, mu 12/130)
"""
import json
import types

import h5py
import numpy as np
import pytest

from simbanator.histories import links as LK
from simbanator.histories import mergers as MG
from simbanator.histories import properties as PR
from simbanator.histories import trees as TR
from simbanator.io import config, products

R = lambda a, b: list(range(a, b + 1))
RUN = {
    99: [(R(0, 99), 100), (R(100, 149), 50), (R(200, 209), 10)],
    100: [(R(0, 99), 100), (R(100, 129), 30), (R(200, 209), 10), (R(300, 339), 40)],
    101: [(R(200, 209) + R(300, 302), 12), (R(0, 129), 130), (R(303, 339), 37)],
    102: [(R(0, 129) + R(200, 209), 145), (R(303, 339), 37)],
}


@pytest.fixture
def run(tmp_path, monkeypatch):
    cfg = tmp_path / "simulations.json"
    cfg.write_text(json.dumps({"simulations": {}, "paths": {"output_root": str(tmp_path / "out")}}))
    monkeypatch.setattr(config, "CONFIG_FILE", cfg)
    rng = np.random.default_rng(1)
    for s, gals in RUN.items():
        ids = np.concatenate([g[0] for g in gals]).astype(np.int64)
        perm = rng.permutation(len(ids))                  # snapshot order != galaxy order
        snap_ids = ids[perm]
        where = np.argsort(perm)                          # position of ids[i] in the snapshot
        start, end, k = [], [], 0
        for g in gals:
            start.append(k); k += len(g[0]); end.append(k)
        with h5py.File(tmp_path / f"snap_{s}.hdf5", "w") as f:
            f.create_dataset("PartType4/ParticleIDs", data=snap_ids)
        with h5py.File(tmp_path / f"cat_{s}.hdf5", "w") as f:
            g = f.create_group("galaxy_data")
            g["slist_start"], g["slist_end"] = start, end
            g["lists/slist"] = where
            g["dicts/masses.stellar"] = [float(m) for _, m in gals]
            f.create_group("simulation_attributes").attrs["redshift"] = float(102 - s)
    sb = types.SimpleNamespace(name="toy", get_caesar_file=lambda s: str(tmp_path / f"cat_{int(s)}.hdf5"),
                               get_snapshot_file=lambda s: str(tmp_path / f"snap_{int(s)}.hdf5"))
    for s in (100, 101, 102):
        p0 = LK.galaxy_star_ids(sb.get_caesar_file(s - 1), sb.get_snapshot_file(s - 1))
        p1 = LK.galaxy_star_ids(sb.get_caesar_file(s), sb.get_snapshot_file(s))
        m0 = [m for _, m in RUN[s - 1]]; m1 = [m for _, m in RUN[s]]
        L = LK.build_links(p0, p1, m0, m1)
        LK.write_links(LK.links_path("toy", s), L, s)
        LK.write_skips(LK.skip_path("toy", s), LK.skip_links(s, p1, lambda q: None,
                                                             np.where(LK.nonreciprocal(L))[0]), s)
    return sb


def test_star_ids_and_links(run):
    ids, own, n = LK.galaxy_star_ids(run.get_caesar_file(101), run.get_snapshot_file(101))
    assert n == 3 and np.all(np.diff(ids) > 0)
    assert sorted(ids[own == 1].tolist()) == R(0, 129)
    L = LK.read_links("toy", 101)
    assert L["cur/main"].tolist() == [2, 0, 3]            # C keeps C (10 > 3 stars of D); A+B main = A
    assert L["cur/second"].tolist() == [3, 1, -1]
    assert L["prev/desc"].tolist() == [1, 1, 0, 2]
    np.testing.assert_allclose(L["prev/desc_frac"], [1.0, 1.0, 1.0, 37 / 40])
    assert products.check("starid_links", sim="toy", snap="101")["status"] == "ok"


def test_progenitor_links_and_branches(run):
    assert TR.main_progenitors(run, 102).tolist() == [1, 2]
    assert TR.main_progenitors(run, 100).tolist() == [0, 1, 2, -1]
    assert LK.progenitor_links(run, 99) is None            # no catalogue before 99
    np.testing.assert_array_equal(TR.main_descendants(run, 101, [0, 1, 2]), [np.nan, 0, 1])
    with pytest.raises(FileNotFoundError, match="build_starid_links_job"):
        LK.read_links("toy", 103)
    h = PR.HDF5BuildHistory(run, None)
    idx = h.get_history_indx([0], 102, 99)
    assert [idx[str(s)][0] for s in (102, 101, 100, 99)] == [0, 1, 0, 0]
    with pytest.raises(ValueError):
        LK.progenitor_links(run, 101, links="other")


def test_starid_mergers(run):
    m101 = MG.starid_mergers("toy", 101)
    assert len(m101) == 1                                   # D's 3 stripped stars are not a merger
    r = m101.iloc[0]
    assert (r.gal, r.main_prev, r.sat_prev, r.n_shared) == (1, 0, 1, 30)
    assert r.snap_peak == 99 and r.mu == pytest.approx(0.5) and r.kind == "major"   # peak mass, not 30/100
    no_peak = MG.starid_mergers("toy", 101, peak_window=0).iloc[0]
    assert no_peak.mu == pytest.approx(0.3)
    m102 = MG.starid_mergers("toy", 102)
    r = m102.iloc[0]
    assert (r.gal, r.sat_prev, r.main_prev) == (0, 0, 1)
    assert r.mu == pytest.approx(12 / 130) and r.kind == "accretion"
    assert MG.starid_mergers("toy", 102, mu_minor=0.05).iloc[0].kind == "minor"
    br = MG.branch_mergers("toy", [102, 101, 100], [0, 1, 0])
    assert br.snap.tolist() == [102, 101] and br.kind.tolist() == ["accretion", "major"]


def test_anchor_histories_on_starid_links(run, tmp_path):
    """G4: the main branches of two anchor galaxies at 102, walked to 99, and the file they are written to."""
    state, absent = PR.anchor_histories(run, {102: [1, 0]}, end_snap={102: 99}, verbose=False)
    st = state[102]
    assert st["ids"].tolist() == [0, 1] and st["snaps"].tolist() == [102, 101, 100, 99]
    np.testing.assert_array_equal(st["data"]["mstar"][:, 0], [145, 130, 100, 100])     # AB+C -> A+B -> A -> A
    np.testing.assert_array_equal(st["data"]["mstar"][:, 1], [37, 37, 40, np.nan])     # D, born at 100
    assert set(absent) >= {"sfr", "mbh"} and np.isnan(st["data"]["sfr"]).all()
    np.testing.assert_array_equal(st["data"]["cat_idx"][:3, 1], st["data"]["cat_idx"][:3, 1].round())  # the chain's own index
    assert np.isnan(st["data"]["cat_idx"][3, 1]) and np.isfinite(st["data"]["cat_idx"][:, 0]).all()
    out = tmp_path / "hist.hdf5"
    PR.write_anchor_histories(out, state)
    with h5py.File(out, "r") as f:
        g = f["snap102"]
        assert g["mstar"].shape == (4, 2) and np.all(np.diff(g["t_yr"][:]) < 0)        # newest first
    from simbanator.histories.events import events_table
    E = events_table(out, box="toy")
    assert E["gal_id"].tolist() == [0, 1] and E["n_step"].tolist() == [4, 3]


def test_empty_catalogue_gives_no_links(tmp_path):
    """An early caesar catalogue with no galaxy has no galaxy_data group: zero galaxies, zero links."""
    from simbanator.histories import links as LK
    cat, snap = tmp_path / "cat.hdf5", tmp_path / "snap.hdf5"
    with h5py.File(cat, "w") as f:
        f.create_group("simulation_attributes").attrs["redshift"] = 9.0
    with h5py.File(snap, "w") as f:
        f[LK.STARS] = np.arange(5)
    empty = LK.galaxy_star_ids(cat, snap)
    assert len(empty[0]) == 0 and empty[2] == 0
    one = (np.array([1, 2, 3]), np.array([0, 0, 0]), 1)
    L = LK.build_links(empty, one)
    assert L["cur/main"].tolist() == [-1] and len(L["prev/desc"]) == 0


def test_starid_walk_stops_at_the_earliest_links(run, tmp_path):
    """No links file below the earliest particle files: the walk ends there (2026-11-28), it never switches links."""
    LK.links_path("toy", 100).unlink()                   # as if snapshot 99's particle file were missing
    assert LK.starid_floor("toy", 102) == 100
    state, _ = PR.anchor_histories(run, {102: [1, 0]}, end_snap={102: 99}, links="starid", verbose=False)
    st = state[102]
    assert st["snaps"].tolist() == [102, 101, 100] and st["end_snap"] == 100 and st["end_snap_requested"] == 99
    out = tmp_path / "hist.hdf5"
    PR.write_anchor_histories(out, state)
    with h5py.File(out, "r") as f:
        assert f["snap102"].attrs["end_snap"] == 100 and f["snap102"].attrs["tree_links"] == "starid"


def test_tree_links_per_box():
    """cis50 / cis50nox have no particle files: caesar progen by default; every other run star-ID + skips."""
    from simbanator.io.registry import tree_links_for
    assert tree_links_for("cis50") == tree_links_for("cis50nox") == "progen"
    assert tree_links_for("cis25") == tree_links_for("cis100") == "starid_skip"


def test_fragment_is_not_a_merger():
    """A star clump split off the central (its main progenitor IS the central) and re-accreted: kind
    'fragment' with its own mass ratio, not a mu = 1 'major merger' (bug found 2026-11-30)."""
    links = {
        102: {"contrib/cur": np.array([0, 0]), "contrib/prev": np.array([0, 1]), "contrib/n": np.array([1000, 20]),
              "cur/main": np.array([0]), "prev/desc": np.array([0, 0]), "prev/desc_frac": np.array([1.0, 1.0]),
              "prev/mstar": np.array([1e11, 4e7])},
        101: {"contrib/cur": np.array([0, 1]), "contrib/prev": np.array([0, 0]), "contrib/n": np.array([1000, 20]),
              "cur/main": np.array([0, 0]), "prev/desc": np.array([0]), "prev/desc_frac": np.array([1.0]),
              "prev/mstar": np.array([1.0004e11])},
    }
    cache = MG._LinkCache("toy", reader=lambda sim, s: links[s] if s in links else (_ for _ in ()).throw(FileNotFoundError))
    M = MG.starid_mergers("toy", 102, cache=cache)
    assert len(M) == 1 and M.iloc[0].kind == "fragment"
    assert M.iloc[0].mu == pytest.approx(4e7 / 1e11)


def test_nonreciprocal_flags_the_satellite_blended_into_its_host():
    """Snapshot s: host H (0) and satellite S (1); at s-1 S was inside H, so S's main progenitor is H, whose
    main descendant is H: S's link is non-reciprocal, H's is not; a galaxy without progenitor is never flagged."""
    L = {"cur/main": np.array([0, 0, -1]), "prev/desc": np.array([0])}
    assert LK.nonreciprocal(L).tolist() == [False, True, False]


def test_toy_links_are_reciprocal(run):
    """In the toy run every main link is reciprocal (the merger at 102 is the satellite's, not the main link)."""
    for s in (100, 101, 102):
        assert not LK.nonreciprocal(LK.read_links("toy", s)).any()


def _ids(*gals):
    """galaxy_star_ids-like tuple from a list of star-ID arrays (one per galaxy)."""
    ids = np.concatenate(gals).astype(np.int64)
    own = np.concatenate([np.full(len(g), i) for i, g in enumerate(gals)])
    o = np.argsort(ids)
    return ids[o], own[o], len(gals)


H, S, F = np.arange(0, 1000), np.arange(1000, 1100), np.arange(2000, 2010)
SNAPS = {98: _ids(np.r_[H, F], S), 99: _ids(np.r_[H, S, F]), 100: _ids(H, S, F)}


def test_skip_links_relink_the_blended_satellite_and_end_the_fragment():
    """98: host (+ clump F) and satellite S apart; 99: all blended; 100: H, S, F apart again.
    S is re-linked to itself at 98 (k = 2); F was never a galaxy of its own: born at 100 (k = -1)."""
    L = LK.build_links(SNAPS[99], SNAPS[100])
    flagged = np.where(LK.nonreciprocal(L))[0]
    assert flagged.tolist() == [1, 2]
    K = LK.skip_links(100, SNAPS[100], SNAPS.get, flagged, kmax=2)
    assert K["k"].tolist() == [2, -1] and K["prog"].tolist() == [1, -1]
    assert K["n_shared"][0] == 100 and K["frac"][0] == 1.0
    K0 = LK.skip_links(100, SNAPS[100], lambda s: None, flagged, kmax=2)
    assert K0["k"].tolist() == [0, 0]                       # untestable: keep the one-step link


def test_walk_jumps_over_the_blended_snapshot():
    """trace_main_branches with a skip: the satellite's row at 99 is empty, at 98 it is the satellite again."""
    mass = {100: np.array([1000.0, 100.0, 10.0]), 99: np.array([1110.0]), 98: np.array([1010.0, 100.0])}
    steps = {100: (np.array([0, 0, 0]), {1: (2, 1), 2: (-1, -1)}), 99: np.array([0]), 98: None}
    st = PR.trace_main_branches({100: [0, 1, 2]}, 100, 98, lambda s: ({"m": mass[s]}, 0.0), steps.get,
                                verbose=False)[100]
    m = st["data"]["m"]
    np.testing.assert_array_equal(m[:, 0], [1000, 1110, 1010])          # the host: unchanged
    np.testing.assert_array_equal(m[:, 1], [100, np.nan, 100])          # S: gap, then itself
    np.testing.assert_array_equal(m[:, 2], [10, np.nan, np.nan])        # F: born at 100


def test_skip_links_job_writes_a_file_per_snapshot(run, monkeypatch):
    """build_starid_skip_links_job on the toy run (every main link reciprocal): one empty file per links file."""
    import importlib.util
    for s in (100, 101, 102):
        LK.skip_path("toy", s).unlink()                    # the fixture wrote them; the job must write them again
    spec = importlib.util.spec_from_file_location("skipjob", str(__import__("pathlib").Path(__file__).parents[1]
                                                                  / "projects/pipeline/jobs" / "build_starid_skip_links_job.py"))
    job = importlib.util.module_from_spec(spec); spec.loader.exec_module(job)
    run.get_catalog_file = run.get_caesar_file
    monkeypatch.setattr(job, "Simulation", lambda sim: run)
    job.main(["toy"])
    for s in (100, 101, 102):
        with h5py.File(LK.skip_path("toy", s), "r") as f:
            assert len(f["gal"]) == 0 and f.attrs["kmax"] == LK.SKIP_KMAX
        assert LK.read_skips("toy", s) == {}


def test_chain_mergers_and_rank(run):
    """histories.chain_mergers / merger_rank (galaxy_movie's GALAXIES = "mergers"): the toy branch 102:0 <- 101:1 <- 100:0."""
    import pandas as pd
    from simbanator.histories import gallery as GA
    t = np.array([0.0, 1.0, 2.0])
    Rs = [dict(t=t, z=2.0 - t, snap=np.array([100, 101, 102]), cat_idx=np.array([0.0, 1.0, 0.0]), lms=t)]
    F = pd.DataFrame([dict(snap=102, gal_id=0, ridx=0, uniq=True)])
    M = GA.chain_mergers(GA.chain_frames(F, Rs, (102, 0)), "toy")
    assert M[["esnap", "kind", "sat"]].values.tolist() == [[101, "major", 1]] and M["t"].iloc[0] == 1.0
    M = GA.chain_mergers(GA.chain_frames(F, Rs, (102, 0)), "toy", mu_minor=0.05)
    assert M["kind"].tolist() == ["major", "minor"]
    rk = GA.merger_rank(F, Rs, "toy", mu_minor=0.05, verbose=False)
    assert rk[["n_major", "n_minor", "n_mergers"]].values.tolist() == [[1, 1, 2]]
    assert GA.merger_rank(F, Rs, "toy", mu_minor=0.05, t_range=(1.5, None), verbose=False)["n_mergers"].tolist() == [1]
