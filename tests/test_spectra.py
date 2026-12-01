"""G6: rt.spectra against omega_feasibility's lines.py / spectra.py (the code it was lifted from).

The pure-numpy parts are compared on synthetic spectra; the Synthesizer wiring (galaxy_spectrum vs spectra.py's
build_snapshot body) on a fake synthesizer / unyt, since neither is installed in pd39 or locally.
"""
import sys
import types

import numpy as np
import pytest

from simbanator.rt import spectra as S

LN = pytest.importorskip("omega_feasibility.lines")
SP = pytest.importorskip("omega_feasibility.spectra")
C = pytest.importorskip("omega_feasibility.config")


def _line_set():
    ids = sorted(set(S.LINES.values()) | {i for v in S.EW_LINES.values() for i in v} | {S.LYA_ID, "H 1 4340.47A"},
                 key=lambda i: float(i.split()[-1][:-1]))
    return ids, np.array([float(i.split()[-1][:-1]) for i in ids])


def _galaxy(seed=0, n=3):
    rng = np.random.default_rng(seed)
    lam = np.geomspace(800.0, 8000.0, 4000)
    ls = 1e28 * (lam / 1500.0) ** (-0.4 + 0.1 * rng.normal(size=(n, 1))) * (1 + 0.3 * (lam > 3646))
    ln = 0.1 * ls * (1 + (lam < 3646))
    ids, ll = _line_set()
    L = 1e41 * rng.uniform(0.01, 3, size=(n, len(ids)))
    return lam, ls, ln, ids, ll, L


def test_knob_defaults_match_omega_config():
    d = S.SPECTRA_DEFAULTS
    assert (d["grid"], d["grid_oh"], d["z_match"], d["rescale_cn"]) == (C.LINE_GRID, C.LINE_GRID_OH, C.LINE_Z_MATCH,
                                                                          C.LINE_RESCALE_CN)
    assert (d["age_max_myr"], tuple(d["lam_range"]), d["sigma_kms"], d["R"], tuple(d["r_blend"])) == (
        C.LINE_AGE_MAX_MYR, tuple(C.SPEC_LAM_RANGE), C.SPEC_SIGMA_KMS, C.SPEC_R, tuple(C.SPEC_R_BLEND))
    assert (d["t2"], d["ne_cm3"], d["icf_n"], d["ha_logc"], d["ha_lowz_Z"], d["ha_lowz_age_myr"]) == (
        C.LINE_T2, C.LINE_NE_CM3, C.LINE_ICF_N, C.HA_SFR_LOGC, C.HA_SFR_LOWZ_Z, C.HA_SFR_LOWZ_AGE_MYR)
    assert d["cont_av_factor"] == C.SPEC_CONT_AV_FACTOR
    assert S.METAL_COLS == C.METAL_COLS and S.ATOMIC_MASS == C.ATOMIC_MASS
    assert S.LINES == LN.LINES and S.ELEMENT == LN.ELEMENT
    assert S.EW_LINES == SP.EW_LINES and S.BLEND == SP.BLEND and S.BETA_WINDOWS == SP.BETA_WINDOWS


def test_measure_identical():
    lam, ls, ln, ids, ll, L = _galaxy()
    for k in range(len(L)):
        a = S.measure(lam, ls[k], ln[k], ll, L[k], ids, r_blend=C.SPEC_R_BLEND, sigma_kms=C.SPEC_SIGMA_KMS)
        b = SP.measure(lam, ls[k], ln[k], ll, L[k], ids)
        assert a.keys() == b.keys()
        for key in a:
            assert np.array_equal(a[key], b[key], equal_nan=True), key


def test_render_and_observed_frame_identical():
    lam, ls, ln, ids, ll, L = _galaxy(1)
    out = np.geomspace(1100, 7000, 900)
    for igm in (True, False):
        a = S.render(out, lam, ls + ln, ll, L, 1000.0, sigma_kms=50.0, igm=igm, line_ids=ids)
        b = SP.render(out, lam, ls + ln, ll, L, 1000.0, igm=igm, line_ids=ids)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    # spectra.analogue_spectra's frame: render, Calzetti screen, 4 pi dL^2 (1 + z)
    from astropy.cosmology import FlatLambdaCDM
    um, z, av = np.geomspace(0.8, 5.2, 700), 6.7, 0.4
    f = S.observed_frame(um, z, lam, ls + ln, ll, L, 1000.0, av=av, line_ids=ids)
    lr = um * 1e4 / (1 + z)
    c, l = SP.render(lr, lam, ls + ln, ll, L, 1000.0, line_ids=ids)
    k = SP.calzetti_k(lr) / 4.05
    t = c * 10 ** (-0.4 * k * av * C.SPEC_CONT_AV_FACTOR) + l * 10 ** (-0.4 * k * av)
    dl = FlatLambdaCDM(**SP.SIMBA_COSMO).luminosity_distance(z).to("cm").value
    assert np.allclose(f, t / (4 * np.pi * dl ** 2 * (1 + z)), rtol=1e-12, atol=0)


def test_small_helpers_identical():
    lam = np.geomspace(900, 30000, 200)
    assert np.array_equal(S.calzetti_k(lam), SP.calzetti_k(lam))
    assert np.array_equal(S.fwhm_aa(lam, 300.0), SP.fwhm_aa(lam, 300.0))
    rng = np.random.default_rng(3)
    met = np.column_stack([rng.uniform(1e-4, 0.03, 50), rng.uniform(0.24, 0.3, 50)] + [rng.uniform(1e-6, 5e-3, 50)
                                                                                    for _ in range(3)])
    a, b = S.particle_numbers(met), LN.particle_numbers(met)
    assert all(np.array_equal(a[k], b[k]) for k in b)
    pat = dict(logZ=np.linspace(-4, -1.5, 40), oh12=np.linspace(6.6, 9.2, 40), logCO=np.linspace(-0.9, -0.2, 40),
               logNO=np.linspace(-1.6, -0.6, 40))
    lz = S.grid_metallicity(a, np.log10(met[:, 0]), pat)
    assert np.array_equal(lz, LN.grid_metallicity(b, np.log10(met[:, 0]), pat))
    for x, y in zip(S.cn_factors(a, lz, pat), LN.cn_factors(b, lz, pat)):
        assert np.array_equal(x, y)
    t3 = np.linspace(0.8, 2.0, 7)
    assert np.array_equal(S.t2_from_t3(t3, C.LINE_T2), LN.t2_from_t3(t3))
    lu = np.linspace(-3.5, -1, 9)
    assert np.array_equal(S.icf_c(lu, [0.1, -0.2, 0.3], (-2.6, -2.0)), LN.icf_c(lu, [0.1, -0.2, 0.3], (-2.6, -2.0)))


# ── the Synthesizer wiring on a fake synthesizer / unyt ─────────────────────────────────────────────

class _Q(np.ndarray):
    def to(self, unit):
        return np.asarray(self)


def _fake_modules(lam, line_ids):
    lam = np.asarray(lam, float)
    lline = {i: float(i.split()[-1][:-1]) for i in line_ids}
    unit = type("U", (), {"__array_ufunc__": None, "__rmul__": lambda self, x: np.asarray(x, float)})()
    unyt = types.ModuleType("unyt"); unyt.Msun = unyt.yr = unyt.angstrom = unit
    syn = types.ModuleType("synthesizer"); part = types.ModuleType("synthesizer.particle")
    em = types.ModuleType("synthesizer.emission_models")

    class Model:
        def __init__(self, grid=None, fesc=0.0, per_particle=False):
            self.label, self.per_particle = type(self).__name__, per_particle

    TransmittedEmission = type("TransmittedEmission", (Model,), {})
    NebularContinuumEmission = type("NebularContinuumEmission", (Model,), {})
    NebularLineEmission = type("NebularLineEmission", (Model,), {})

    class Stars:
        def __init__(self, initial_masses, ages, metallicities, fesc=0.0):
            self.m, self.a, self.z = np.asarray(initial_masses), np.asarray(ages), np.asarray(metallicities)
            self.spectra, self.lines, self.particle_lines = {}, {}, {}

        def get_spectra(self, model, verbose=False, nthreads=1):
            s = 1.0 if model.label == "TransmittedEmission" else 0.1
            per = self.m[:, None] * s * (lam / 1500.0) ** (-1 - np.log10(self.a)[:, None] / 20) * (1 + 50 * self.z[:, None])
            self.spectra[model.label] = types.SimpleNamespace(lnu=per.sum(0).view(_Q))

        def get_lines(self, want, model, verbose=False, nthreads=1):
            g = np.array([[1e30 * np.exp(-a / 1e7) * (1 + 30 * z) * (1 + lline[i] / 1e4) for i in want]
                          for a, z in zip(self.a, self.z)]) * self.m[:, None]
            ns = types.SimpleNamespace(line_ids=list(want)[::-1], luminosity=(g.sum(0) if not model.per_particle
                                                                              else g)[..., ::-1].view(_Q))
            (self.particle_lines if model.per_particle else self.lines)[model.label] = ns

    part.Stars = Stars
    em.TransmittedEmission, em.NebularContinuumEmission, em.NebularLineEmission = (
        TransmittedEmission, NebularContinuumEmission, NebularLineEmission)
    return {"unyt": unyt, "synthesizer": syn, "synthesizer.particle": part, "synthesizer.emission_models": em}


def test_galaxy_spectrum_matches_build_snapshot(monkeypatch):
    import h5py
    lam = np.geomspace(800, 8000, 600)
    ids, ll = _line_set()
    for k, m in _fake_modules(lam, ids).items():
        monkeypatch.setitem(sys.modules, k, m)
    grid = types.SimpleNamespace(lam=lam)
    pat = dict(logZ=np.linspace(-4, -1.5, 40), oh12=np.linspace(6.6, 9.2, 40), logCO=np.linspace(-0.9, -0.2, 40),
               logNO=np.linspace(-1.6, -0.6, 40))
    rng = np.random.default_rng(5)
    n = 60
    gid = np.repeat([3, 7, 11], n // 3)
    age = np.r_[rng.uniform(0.5, 300, n - 6), [1, 2, 3, 400, 500, 600]].astype(float)
    mass = rng.uniform(1e5, 3e5, n)
    met = np.column_stack([rng.uniform(1e-4, 0.02, n), rng.uniform(0.24, 0.3, n)] + [rng.uniform(1e-6, 5e-3, n)
                                                                                  for _ in range(3)])
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.h5")
        with h5py.File(p, "w") as f:
            g = f.create_group("snap036"); g.attrs.update(snap=36, z_target=6, z=6.0)
            g["galaxy_id"], g["age_myr"], g["mass"], g["met"] = gid, age, mass, met
        with h5py.File(p, "r") as f:
            monkeypatch.setattr(SP, "store_pairs", lambda sim: None)
            df, arr = SP.build_snapshot(grid, pat, ids, ll, f["snap036"], "cis25", pairs=None)
    for k, gal in enumerate(np.unique(gid)):
        s = gid == gal
        lam2, ls, ln, L = S.galaxy_spectrum(grid, pat, mass[s], age[s], met[s], ids,
                                            z_match=C.LINE_Z_MATCH, rescale_cn=C.LINE_RESCALE_CN,
                                            age_max_myr=C.LINE_AGE_MAX_MYR)
        assert np.array_equal(lam2, lam)
        assert np.allclose(ls, arr["cont_star"][k], rtol=1e-6) and np.allclose(ln, arr["cont_neb"][k], rtol=1e-6)
        assert np.array_equal(L, arr["line_lum"][k])
        m = S.measure(lam, ls, ln, ll, L, ids)
        assert np.isclose(m["muv"], df["muv"].iloc[k], rtol=1e-6, atol=1e-9)
