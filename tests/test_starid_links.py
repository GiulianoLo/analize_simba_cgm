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
        LK.write_links(LK.links_path("toy", s), LK.build_links(p0, p1, m0, m1), s)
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
