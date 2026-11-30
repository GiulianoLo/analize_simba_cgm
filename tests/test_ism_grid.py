"""View V7: the ISM-grid columns and a track."""
import numpy as np
import pandas as pd

from simbanator.selection import ism_columns
from simbanator.plotting.ism_grid import ISM_AXES, ism_track


def test_ism_columns():
    cat = pd.DataFrame(dict(mstar=[1e10, 1e11], mdust=[1e6, 0.0], mh2=[1e8, 1e9], mgas=[2e8, 3e9], sfr=[0.1, -1.0],
                            r_half_star=[2.0, 4.0]))
    G = ism_columns(cat)
    assert np.allclose(G["fdust"], [1e-4, 0.0]) and np.allclose(G["fh2"], [1.36e-2, 1.36e-2])
    assert np.allclose(G["ssfr"], [1e-11, 0.0], rtol=1e-12)                   # a negative SFR becomes zero, kept
    assert np.isclose(G["sig_e"].iloc[0], 0.5 * 1e10 / (np.pi * 1.5 ** 2))


def test_ism_track_floor_and_gas_row():
    rng = np.random.default_rng(1)
    n = 200
    F = pd.DataFrame(dict(age=rng.uniform(1, 5, n), ssfr=np.r_[np.zeros(20), 10 ** rng.uniform(-12, -10, n - 20)],
                          fdust=10 ** rng.uniform(-5, -3, n), fgas=np.full(n, 0.05), fh2=np.full(n, 0.01)))
    tr, x, y = ism_track(F, ISM_AXES["ssfr"], ISM_AXES["fdust"], nbins=4, nmin=30)
    assert len(tr) == 4 and np.isclose(np.nanmin(x), -13.0)           # zero sSFR sits at the 1e-13 floor
    ys = dict(ISM_AXES["fh2"], sim_raw="fgas")
    tr, _, y = ism_track(F, ISM_AXES["age"], ys, nbins=4, nmin=30)
    assert np.allclose(tr["y"], np.log10(0.05))                        # the gas row reads fgas for the simulation
