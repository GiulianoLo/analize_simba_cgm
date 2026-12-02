"""The movie (histories.chain_frames + plotting.movie): one orientation, one scale per field, missing cutouts dropped."""
import os

import numpy as np
import pandas as pd
import pytest

from simbanator.histories import gallery as G
from simbanator.plotting import movie as M


class _Stub:
    """A ReducedRender stand-in: a disc of gas + stars whose dust fades with the snapshot; every from_epoch logged."""
    opened, CHANNEL_CMAPS = [], {}

    def __init__(self, snap, gx, frame=None, **kw):
        rng = np.random.default_rng(snap)
        n = 400
        pos = rng.normal(0, 3, (n, 3)) * [1, 1, 0.2]
        vel = np.cross([0, 0, 1.0], pos) * 20 + 50.0 * pos / np.linalg.norm(pos, axis=1)[:, None]   # rotation + outflow
        self.parts = dict(gas=dict(pos=pos, vel=vel + 100.0, m_gas=np.full(n, 1e6), m_dust=np.full(n, 1e4 / snap),
                                   member=np.ones(n, bool)),
                          star=dict(pos=pos, vel=vel, m_star=np.full(n, 1e7), member=np.ones(n, bool)))
        self.redshift, self.snap, self.gx = 1.0 / snap, snap, gx
        self.evecs = np.eye(3) if frame is None else np.roll(np.eye(3), snap % 3, axis=1)
        self.frame_info = dict(frame=frame or "stellar", coherence=0.9)
        _Stub.opened.append((snap, gx, frame))

    @classmethod
    def from_epoch(cls, reduced_dir, snap, gx, prefix="m25n512", members_only=True, frame=None, **kw):
        return cls(snap, gx, frame=frame)

    def set_evecs(self, evecs, label="imposed", info=None):
        self.evecs = np.asarray(evecs, float)

    def project(self, comp="gas", spos="faceon", what="pos"):
        return np.asarray(self.parts[comp][what], float) @ self.evecs

    def _img(self, w, xyz, ex, xsize):
        h, _, _ = np.histogram2d(xyz[:, 1], xyz[:, 0], bins=xsize, range=[[-ex, ex], [-ex, ex]], weights=w)
        return h

    def sigma_map(self, field="dust", ex=20.0, spos="faceon", xsize=400, **kw):
        comp, key = {"star": ("star", "m_star"), "gas": ("gas", "m_gas"), "dust": ("gas", "m_dust")}[field]
        return self._img(self.parts[comp][key], self.project(comp, spos), ex, xsize), [-ex, ex, -ex, ex]

    def weighted_map(self, quantity, comp="gas", weight="m_gas", ex=20.0, spos="faceon", xsize=400, fill=np.nan):
        w, xyz = self.parts[comp][weight], self.project(comp, spos)
        num, den = self._img(w * np.asarray(quantity, float), xyz, ex, xsize), self._img(w, xyz, ex, xsize)
        return np.divide(num, den, out=np.full_like(num, fill), where=den > 0), [-ex, ex, -ex, ex]


def _frames(tmp_path, have=(100, 101, 103, 104)):
    t = np.arange(5, dtype=float)
    R = [dict(t=t, z=4.0 - t, snap=np.arange(100, 105), cat_idx=np.arange(5) + 0.0, lssfr=-10 - t, lfd=-3 - t / 2)]
    F = pd.DataFrame([dict(snap=104, gal_id=7, ridx=0, t_jet=1.1, t_sft=2.0, t_qt=3.0, t_anchor=4.0)])
    E = G.chain_frames(F, R, (104, 7))
    for s, g in zip(E["esnap"], E["gx"]):
        if s in have:
            p = G.cutout_path(tmp_path, s, g)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").close()
    return E


def test_one_orientation_and_missing_frames(tmp_path):
    E = _frames(tmp_path)
    _Stub.opened.clear()
    cells, info = M.render_frames(E, str(tmp_path), renderer=_Stub, verbose=False, xsize=32, fields=("rgb", "dust", "vr"))
    assert info["missing"] == [(102, 2)] and cells[2] is None and info["n_drawn"] == 4
    assert info["frame"]["at_snap"] == 104                        # "anchor": the last drawn frame's spin
    assert _Stub.opened[0] == (104, 4, "H2_L")                     # the reference opened with the frame ...
    assert all(f is None for _, _, f in _Stub.opened[1:])          # ... every frame then opened without one
    assert np.nanmax(cells[0]["map_vr@faceon"]) > 0 and "map_dust@edgeon" in cells[0]                       # the outflow survives the bulk subtraction


def test_scales_shared_and_movie_written(tmp_path):
    E = _frames(tmp_path)
    cells, info = M.render_frames(E, str(tmp_path), renderer=_Stub, verbose=False, xsize=32, fields=("rgb", "dust", "vr"),
                                  frame_at="sft")
    assert info["frame"]["at_snap"] in (101, 103)                 # the sft snapshot (102) has no cutout: the nearest
    S = M.movie_scales([c for c in cells], cmaps={}, fields=("rgb", "dust", "vr"), xsize=32)
    lo, hi, lg = S["dust"][:3]
    assert lg and hi > lo and S["vr"][0] == -S["vr"][1]
    out = M.view_movie(E, cells, outdir=str(tmp_path / "out"), stem="m", cmaps={}, verbose=False, xsize=32,
                       fields=("rgb", "dust", "vr"), dpi=30, panel_in=1.5)
    assert os.path.exists(tmp_path / "out" / "m_cis25.gif") and len(out["table"]) == 4
    assert list(out["table"]["esnap"]) == [100, 101, 103, 104]


def test_frame_at_unknown_event_raises(tmp_path):
    E = _frames(tmp_path)
    with pytest.raises(KeyError):
        M.render_frames(E, str(tmp_path), renderer=_Stub, verbose=False, xsize=16, frame_at="z0")


def test_forward_leg_appended_and_anchor_orientation(tmp_path):
    """chain_frames(after=...) runs past the anchor; frame_at = "anchor" stays on the anchor, not on the last frame."""
    t = np.arange(5, dtype=float)
    R = [dict(t=t, z=4.0 - t, snap=np.arange(100, 105), cat_idx=np.arange(5) + 0.0, lssfr=-10 - t, lfd=-3 - t / 2)]
    F = pd.DataFrame([dict(snap=104, gal_id=7, ridx=0, t_jet=1.1, t_sft=2.0, t_qt=3.0, t_anchor=4.0)])
    A = pd.DataFrame(dict(esnap=[104, 105, 106], gx=[9, 11, 12], t=[4.0, 5.0, 6.0], z=[0.0, -1.0, -2.0],
                          lssfr=[-14.0, -15.0, -16.0]))          # the 104 row duplicates the anchor: dropped
    E = G.chain_frames(F, R, (104, 7), after=A)
    assert list(E["esnap"]) == [100, 101, 102, 103, 104, 105, 106]
    assert list(E["leg"]) == ["history"] * 5 + ["descendant"] * 2 and E.attrs["n_after"] == 2
    assert np.isnan(E["lfd"].iloc[-1]) and E["lssfr"].iloc[-1] == -16.0   # a quantity the leg lacks is NaN
    Et = G.chain_frames(F, R, (104, 7), after=A, t_range=(3.5, None))
    assert list(Et["esnap"]) == [104, 105, 106]
    for s, g in zip(E["esnap"], E["gx"]):
        p = G.cutout_path(tmp_path, s, g)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").close()
    cells, info = M.render_frames(E, str(tmp_path), renderer=_Stub, verbose=False, xsize=16, fields=("dust",))
    assert info["frame"]["at_snap"] == 104


def test_descendant_chains_walks_the_z0_main_branch(tmp_path, monkeypatch):
    """Toy run, snapshots 10-13: anchor (10, 1) -> 11: 0 -> 12: 2 -> 13: 0 (the z0 galaxy); (10, 0) merges into it as
    the minor partner (no descendant); every column on the anchor histories' definitions."""
    import h5py
    from simbanator.histories import links as L
    z = {10: 1.0, 11: 0.6, 12: 0.3, 13: 0.0}
    n = {10: 2, 11: 1, 12: 3, 13: 1}
    for s in z:
        with h5py.File(tmp_path / f"c{s}.h5", "w") as f:
            f.create_group("simulation_attributes").attrs["redshift"] = z[s]
            m = np.full(n[s], 1e10) * (1 + np.arange(n[s]))
            f["galaxy_data/dicts/masses.stellar"] = m
            f["galaxy_data/sfr"] = np.full(n[s], 1e-2 * s)
            f["galaxy_data/dicts/masses.dust"] = m * 10.0 ** -(s - 6)      # log Md/M* = 6 - s
    main = {11: np.array([1]), 12: np.array([-1, -1, 0]), 13: np.array([2])}

    class SB:
        name = "toy"

        def get_caesar_file(self, s):
            return str(tmp_path / f"c{s}.h5")

    monkeypatch.setattr(L, "main_progenitor_steps", lambda sb, s, links=None: (main.get(s), {}))
    D = G.descendant_chains(SB(), [(10, 1), (10, 0)], 13, derived=dict(floor=-9.0))
    assert D[(10, 0)] is None
    d = D[(10, 1)]
    assert list(d["esnap"]) == [11, 12, 13] and list(d["gx"]) == [0, 2, 0] and d.attrs["z0_gal"] == 0
    assert np.all(np.diff(d["t"]) > 0)
    assert np.allclose(d["lfd"], [-5.0, -6.0, -7.0])
    assert G.z0_descendants(SB(), [(10, 1), (10, 0)], 13) == {(10, 1): 0, (10, 0): None}



def test_dithered_gif_has_no_bands():
    """The GIF palette: a smooth gradient, quantized plainly, comes out in flat bands; dithered, its local mean stays on
    the true colour (what the eye averages)."""
    from PIL import Image
    from scipy.ndimage import uniform_filter
    y, x = np.mgrid[0:1:200j, 0:1:200j]
    a = np.stack([0.2 + 0.6 * x, 0.1 + 0.5 * y, 0.3 + 0.7 * x * y], -1)
    src = Image.fromarray((np.concatenate([a, a[:, ::-1, [2, 0, 1]], a[::-1, :, [1, 2, 0]]], 1) * 255).astype(np.uint8))
    ref = np.asarray(src, float)
    plain = np.asarray(src.quantize(colors=48).convert("RGB"), float)
    dith = M._dither(src, colors=48)
    assert dith.mode == "P"
    dith = np.asarray(dith.convert("RGB"), float)
    err = lambda g: np.abs(uniform_filter(g, (5, 5, 1)) - uniform_filter(ref, (5, 5, 1))).mean()
    assert err(dith) < 0.5 * err(plain)



def test_mp4_args_profile():
    a = M._mp4_args("baseline")
    assert a[a.index("-profile:v") + 1] == "baseline" and a[a.index("-pix_fmt") + 1] == "yuv420p"
    assert "-profile:v" not in M._mp4_args(None)


def test_views_rows_and_merger_marks(tmp_path):
    """spos = two views -> two rows on one scale per field; the chain's mergers named on the frame where they land."""
    E = _frames(tmp_path)
    E.attrs["mergers"] = pd.DataFrame(dict(esnap=[101, 102], t=[1.0, 2.0], z=[3.0, 2.0], kind=["major", "minor"],
                                           mu=[0.5, 0.125], sat=[3, 4]))
    cells, info = M.render_frames(E, str(tmp_path), renderer=_Stub, verbose=False, xsize=16,
                                  fields=("star", "gas", "dust"), spos=("faceon", "edgeon"))
    assert all(f"map_{f}@{v}" in cells[0] for f in ("star", "gas", "dust") for v in ("faceon", "edgeon"))
    out = M.view_movie(E, cells, outdir=str(tmp_path / "o"), stem="m", cmaps={}, verbose=False, xsize=16, dpi=30,
                       panel_in=1.2, fields=("star", "gas", "dust"), spos=("faceon", "edgeon"))
    T = out["table"]
    assert len(out["fig"].axes) >= 6 + 3 and "has_dust_edgeon" in T
    assert T["merger"].tolist() == ["", "major merger 1:2", "minor merger 1:8", ""]   # 102 has no cutout: next frame
    with pytest.raises(ValueError):
        M.views("sideways")


def test_jet_window_starts_pre_snapshots_before_the_jet():
    """qg_pair_movies: the window = PRE_JET chain snapshots before the snapshot nearest t_jet, up to the anchor."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "projects", "visuals"))
    from _vis import jet_window
    t = np.arange(10, dtype=float)
    R = [dict(t=t, z=9.0 - t, snap=np.arange(100, 110), cat_idx=np.arange(10) + 0.0, lssfr=-10 - t)]
    F = pd.DataFrame([dict(snap=109, gal_id=7, ridx=0, t_jet=5.2, t_sft=7.0, t_qt=8.0, t_anchor=9.0)])
    w = jet_window(F, R, (109, 7), pre=3)
    assert list(w["esnap"]) == list(range(102, 110)) and w.attrs["i_jet"] == 3 and w.attrs["pre_short"] == 0
    w = jet_window(F.assign(t_jet=1.0), R, (109, 7), pre=3)       # the chain starts 1 snapshot before the jet
    assert w["esnap"].iloc[0] == 100 and w.attrs["i_jet"] == 1 and w.attrs["pre_short"] == 2
    assert jet_window(F.assign(t_jet=np.nan), R, (109, 7)) is None


def test_find_ffmpeg_takes_an_explicit_path(tmp_path, monkeypatch):
    """the mp4 check finds an ffmpeg that is not on the PATH (a kernel whose conda env is not activated)."""
    from simbanator.plotting.movie import find_ffmpeg
    exe = tmp_path / "ffmpeg"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    hit, tried = find_ffmpeg(str(exe))
    assert hit == str(exe) and tried[0] == str(exe)
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path.parent))
    (tmp_path.parent / "bin").mkdir(exist_ok=True)
    (tmp_path.parent / "bin" / "ffmpeg").write_text("#!/bin/sh\n")
    (tmp_path.parent / "bin" / "ffmpeg").chmod(0o755)
    import matplotlib as mpl
    monkeypatch.setitem(mpl.rcParams, "animation.ffmpeg_path", "ffmpeg")
    hit, _ = find_ffmpeg()
    assert hit is not None


def test_gas_end_leg_stops_at_the_first_gas_free_snapshot():
    """qg_pair_movies TO_GAS_END: the forward leg ends ON the first snapshot with M_gas = 0, appended after the anchor."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "projects", "visuals"))
    from _vis import gas_end_leg, jet_window
    A = pd.DataFrame(dict(esnap=[110, 111, 112, 113], gx=[1, 1, 2, 2], t=[10.0, 11, 12, 13], z=[0.3, 0.2, 0.1, 0.0],
                          lfgas=[-1.0, -2.5, np.nan, -1.0]))       # gas gone at 112, back at 113: stop at 112
    leg = gas_end_leg(A)
    assert list(leg["esnap"]) == [110, 111, 112] and leg.attrs["gas_end"] == 112
    assert list(gas_end_leg(A, lfgas_min=-2.0)["esnap"]) == [110, 111]          # a threshold: 111 counts as gas-free
    assert gas_end_leg(A.assign(lfgas=-1.0)).attrs["gas_end"] is None and gas_end_leg(None) is None
    t = np.arange(10, dtype=float)
    R = [dict(t=t, z=9.0 - t, snap=np.arange(100, 110), cat_idx=np.arange(10) + 0.0, lssfr=-10 - t)]
    F = pd.DataFrame([dict(snap=109, gal_id=7, ridx=0, t_jet=5.2, t_sft=7.0, t_qt=8.0, t_anchor=9.0)])
    w = jet_window(F, R, (109, 7), pre=3, after=leg)
    assert list(w["esnap"]) == list(range(102, 113)) and list(w["leg"])[-3:] == ["descendant"] * 3
    assert w.attrs["i_jet"] == 3
