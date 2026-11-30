"""Spatial continuity of traced branches (histories.continuity): a coasting galaxy is continuous across the
periodic boundary, a teleport is a jump, a massive chain that stops is a break."""
import numpy as np
from astropy.cosmology import Planck15

from simbanator.histories.continuity import KM_PER_KPC, S_PER_GYR, continuity_table, step_residuals

BOX = 1000.0                                               # comoving kpc


def _state():
    z = np.array([1.0, 1.1, 1.2, 1.3])                     # rows from the anchor back
    a = 1 / (1 + z)
    t = Planck15.age(z).value
    v = np.array([300.0, 0, 0])                            # km/s, physical, constant
    # comoving position: x(t) = x0 + integral v dt / a ; built step by step with the same midpoint rule
    x = np.zeros((4, 3)); x[-1] = [990.0, 500, 500]         # near the edge: the walk crosses x = 1000
    for i in range(2, -1, -1):
        am = 0.5 * (a[i] + a[i + 1])
        x[i] = x[i + 1] + v * (t[i] - t[i + 1]) * S_PER_GYR / KM_PER_KPC / am
    x %= BOX
    n = 3
    d = {k: np.full((4, n), np.nan) for k in ("x", "y", "z", "vx", "vy", "vz", "rhalf", "mstar", "central", "idx")}
    for j in range(n):
        d["x"][:, j], d["y"][:, j], d["z"][:, j] = x[:, 0], x[:, 1], x[:, 2]
        d["vx"][:, j], d["vy"][:, j], d["vz"][:, j] = v[0], v[1], v[2]
        d["rhalf"][:, j], d["mstar"][:, j], d["central"][:, j], d["idx"][:, j] = 2.0, 1e10, 1.0, j
    d["y"][2, 1] += 300.0                                  # chain 1 teleports at the step row 1 -> 2 ...
    d["mstar"][2, 1] = 1e11                                # ... into a heavier galaxy: a mislink
    for k in d:                                            # chain 2 stops after row 1 while 1e10 Msun
        d[k][2:, 2] = np.nan
    return {100: dict(ids=np.arange(n), snaps=np.array([100, 99, 98, 97]), z=z, data=d)}


def test_coasting_is_continuous_across_the_boundary():
    st = _state()[100]
    R = step_residuals(st, BOX)
    assert np.nanmax(R["resid"][:, 0]) < 1e-6
    assert np.all(R["travel"][:, 0] > 10)                  # it did move (~ 300 km/s x 0.4 Gyr)


def test_teleport_is_a_jump_and_a_stop_is_a_break():
    chains, jumps = continuity_table(_state(), BOX, floor_kpc=30.0, k_rhalf=5.0, break_mstar=1e9)
    c = chains.set_index("gal_id")
    assert c.loc[0, "n_jump"] == 0 and not c.loc[0, "broken"]
    assert c.loc[1, "n_jump"] == 2                         # into the wrong galaxy and back out of it
    assert c.loc[1, "first_jump_snap"] == 99
    assert c.loc[2, "broken"] and c.loc[2, "break_snap"] == 99 and c.loc[2, "n_jump"] == 0
    assert set(jumps.gal_id) == {1} and jumps.resid_kpc.min() > 30


def test_a_skipped_snapshot_is_checked_across_the_gap():
    """A chain with an empty row (a skip link jumped over it): the step is measured to the next filled row."""
    st = _state()[100]
    for k in ("x", "y", "z", "vx", "vy", "vz", "rhalf", "mstar"):
        st["data"][k][1, 0] = np.nan                       # chain 0: row 1 skipped
    R = step_residuals(st, BOX)
    assert np.isnan(R["resid"][1, 0]) and R["nskip"][0, 0] == 2
    assert R["resid"][0, 0] < 1.0                          # coasting over two snapshots: continuous (the one-midpoint
                                                           # scale factor over two steps costs ~0.1 kpc, vs 30 kpc)


def test_off_the_line_with_the_same_mass_is_off_track_not_a_jump():
    """The same detour as the teleport but with the mass kept (a pericentre): off-track, not a mislink."""
    stt = _state()
    stt[100]["data"]["mstar"][2, 1] = 1e10
    chains, jumps = continuity_table(stt, BOX)
    c = chains.set_index("gal_id")
    assert c.loc[1, "n_jump"] == 0 and c.loc[1, "n_offtrack"] == 2
    assert not jumps.mislink.any() and len(jumps) == 2
