"""View V9 (particles.resolved age_tracks / zone_ladder / radial_profiles options) on a toy annulus table."""
import numpy as np
import pandas as pd

from simbanator import stats
from simbanator.particles import resolved as RV


def _toy(seed=1, ngal=40):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(ngal):
        snap = 100 + (g % 3) * 17
        for inc in ("a", "b", "c", "d"):
            for ap, f in (("ap3kpc", 3.0), ("ann10kpc", 1.0), ("ann32kpc", 0.5)):
                rows.append(dict(snap=snap, gal_id=g, incl=inc, aperture=ap, A_V=f * rng.lognormal(0, 0.3),
                                 age_ap=rng.uniform(1, 4), kappa_gas=rng.uniform(0, 1)))
    RF = pd.DataFrame(rows)
    RF["gkey"] = [f"{s}_{g}" for s, g in zip(RF.snap, RF.gal_id)]
    keys = {(int(s), int(g)): ("x" if g % 2 else "y") for s, g in set(zip(RF.snap, RF.gal_id))}
    return RF, keys


def test_zone_ladder_matches_hand_computation():
    RF, keys = _toy()
    E = RV.zone_ladder(RF, keys, quantities=(("A_V", True), ("kappa_gas", False)), order=["x", "y"])
    assert len(E) == 2 * 2 * 3
    m = (RF.aperture == "ap3kpc") & RF.gal_id.isin([g for (s, g), v in keys.items() if v == "x"])
    med, lo, hi, n = stats.grouped_bootstrap_median(np.log10(RF.A_V[m]), RF.gkey[m], n=1000, seed=0)
    r = E[(E.quantity == "A_V") & (E.group == "x") & (E.zone == "ap3kpc")].iloc[0]
    assert np.isclose(r.med, 10 ** med) and np.isclose(r.lo, 10 ** lo) and r.n_gal == n == 20
    # the contrast core - outskirt is log10(3) by construction, up to the noise
    assert abs(r.contrast_med - np.log10(3.0)) < 0.2 and r.contrast_unit == "dex" and r.n_contrast == 20


def test_boot_order_moves_bands_not_medians():
    RF, keys = _toy()
    a = RV.radial_profiles(RF, keys, quantities=("A_V",), annuli=RV.V9_ZONES, boot_order="numeric", nmin=4)
    b = RV.radial_profiles(RF, keys, quantities=("A_V",), annuli=RV.V9_ZONES, boot_order="gkey", nmin=4)
    assert np.allclose(a.med, b.med) and (a.n_dropped == 0).all()


def test_age_tracks_shape_and_threshold():
    RF, keys = _toy(ngal=60)
    D = RV.age_tracks(RF, keys, quantities=(("A_V", True),), annuli=RV.V9_ZONES, nbins=3, nmin=10, nboot=50)
    assert set(D.group) == {"x", "y"} and (D.n_gal >= 10).all()
    assert (D.groupby(["group", "annulus"]).size() == 3).all()
    few = RV.age_tracks(RF, {k: v for k, v in list(keys.items())[:15]}, quantities=(("A_V", True),),
                        annuli=RV.V9_ZONES, nmin=10)
    assert len(few) == 0                                  # below 2 x nmin galaxies: no track
