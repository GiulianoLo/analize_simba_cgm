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
    assert np.nanmax(cells[0]["map_vr"]) > 0                       # the outflow survives the bulk subtraction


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
