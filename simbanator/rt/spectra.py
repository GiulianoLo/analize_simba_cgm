"""Mock spectra of star particles (process map G6): Synthesizer nebular lines + continuum, and what an observer
measures off them.

Lifted from ``omega_feasibility/lines.py`` and ``omega_feasibility/spectra.py`` (method, checks and the known
biases: ``omega_feasibility/LINES.md``). The OMEGA ``config.py`` knobs are parameters here, defaults = the values
of 2026-11-30:

- the particle side: :func:`particle_numbers` (number densities from SIMBA's Metallicity columns),
  :func:`grid_metallicity` (each particle on the grid at its own O/H, or at its total Z), :func:`cn_factors` (its
  C and N lines scaled by its own C/O and N/O over the grid's);
- the grid side (Synthesizer, imported only inside the functions): :func:`load_grid`, :func:`grid_info`,
  :func:`check_grid_oh`, :func:`grid_pattern`, :func:`grid_logU`, :func:`grid_line_set`;
- the emission: :func:`particle_lines` (per particle or summed), :func:`galaxy_spectrum` (stellar + nebular
  continuum of every star, the lines of the young ones; lines kept apart from the continuum);
- the observer (pure numpy): :func:`measure` (M_UV, beta, EW0, xi_ion, Balmer jump, nebular fractions, blending),
  :func:`render` (lines as Gaussians at resolution R on a smoothed continuum), :func:`observed_frame`
  (redshift + Calzetti screen -> f_lambda), :func:`calzetti_k`;
- the line diagnostics (PyNeb, imported inside): :func:`diagnostics` (ne, Te, O/H, C/O, N/O, line ratios,
  SFR(Halpha)), :func:`icf_c`, and the calibrations on the grid itself (:func:`grid_nodes_test`,
  :func:`calibrate_icf_c`, :func:`ha_calibration`).

Every Synthesizer / PyNeb function runs in the Synthesizer environment (not pd39); everything else is numpy.
"""
import warnings

import numpy as np

__all__ = ["C_AA", "C_KMS", "PC_CM", "LYA", "LYA_ID", "CASE_B_HA", "LINES", "ELEMENT", "EW_LINES", "BLEND",
           "BETA_WINDOWS", "UV_WINDOW", "BJ_BLUE", "BJ_RED", "METAL_COLS", "ATOMIC_MASS", "SPECTRA_DEFAULTS",
           "particle_numbers", "grid_info", "check_grid_oh", "grid_pattern", "grid_metallicity", "grid_logU",
           "load_grid", "grid_line_set", "particle_lines", "cn_factors", "line_element", "galaxy_spectrum",
           "lnu_to_llam", "fwhm_aa", "blend_ratio", "measure", "render", "calzetti_k", "observed_frame",
           "atoms", "t2_from_t3", "diagnostics", "icf_c", "grid_nodes_test", "calibrate_icf_c", "ha_calibration"]

C_AA = 2.99792458e18     # speed of light [Angstrom / s]
C_KMS = 2.99792458e5
PC_CM = 3.0856775814913673e18
LYA = 1215.67
LYA_ID = "H 1 1215.67A"
CASE_B_HA = 1.36e-12     # erg per ionising photon in Halpha (case B, 10^4 K; Leitherer & Heckman 1995)

# the diagnostic lines: our key -> grid line id (Cloudy c23 labels)
LINES = {
    "Ha": "H 1 6562.80A", "Hb": "H 1 4861.32A",
    "O3_4363": "O 3 4363.21A", "O3_4959": "O 3 4958.91A", "O3_5007": "O 3 5006.84A",
    "O2_3726": "O 2 3726.03A", "O2_3729": "O 2 3728.81A",
    "O3_1661": "O 3 1660.81A", "O3_1666": "O 3 1666.15A",
    "C3_1907": "C 3 1906.68A", "C3_1909": "C 3 1908.73A",
    "N2_6584": "N 2 6583.45A", "N3_1750": "N 3 1749.67A", "N4_1486": "N 4 1486.50A",
    "S2_6716": "S 2 6716.44A", "S2_6731": "S 2 6730.82A",
    "Ne3_3869": "Ne 3 3868.76A", "He2_1640": "He 2 1640.41A",
}
ELEMENT = {k: k.split("_")[0].rstrip("0123456789") for k in LINES}   # O3_4363 -> O, Ne3_3869 -> Ne, ...
ELEMENT.update(Ha="H", Hb="H")

# rest-frame equivalent widths: name -> the grid lines summed
EW_LINES = {
    "Ha": ["H 1 6562.80A"], "Hb": ["H 1 4861.32A"], "O3_5007": ["O 3 5006.84A"],
    "O3Hb": ["O 3 4958.91A", "O 3 5006.84A", "H 1 4861.32A"], "O3_4363": ["O 3 4363.21A"],
    "O2_3727": ["O 2 3726.03A", "O 2 3728.81A"], "C3_1908": ["C 3 1906.68A", "C 3 1908.73A"],
    "He2_1640": ["He 2 1640.41A"],
}
EW_HALF = 50.0           # Angstrom: the continuum under a line = median continuum L_lambda within +-EW_HALF
# blending: the faint auroral / [NII] line and what lies within +-1 FWHM of it at resolution R
BLEND = {"O3_4363": "O 3 4363.21A", "N2_6584": "N 2 6583.45A"}
# Calzetti et al. (1994) UV windows for beta (Angstrom)
BETA_WINDOWS = [(1268, 1284), (1309, 1316), (1342, 1371), (1407, 1515), (1562, 1583), (1677, 1740),
                (1760, 1833), (1866, 1890), (1930, 1950), (2400, 2580)]
UV_WINDOW = (1450.0, 1550.0)
BJ_BLUE, BJ_RED = (3500.0, 3640.0), (3700.0, 3800.0)   # Balmer jump: <L_nu> of the continuum, either side of 3646

# SIMBA star particles: the Metallicity columns read (mass fractions) and the atomic masses of the number ratios
METAL_COLS = {"Z": 0, "He": 1, "C": 2, "N": 3, "O": 4}
ATOMIC_MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}

SPECTRA_DEFAULTS = dict(
    grid="bpass-2.2.1-bin_chabrier03-0.1,300.0_cloudy-c23.01-sps-resolution0p05",
    grid_oh="gas",           # the grid's O/H the particle is matched to: "gas" (depleted; Synthesizer >= 0.10 grids)
    z_match="OH",            # "OH" (the grid's O/H = the particle's) or "Z" (its total Z)
    rescale_cn=True,         # C and N lines x the particle's C/O, N/O over the grid's
    age_max_myr=50.0,        # the line-emitting particles (older ones carry < 0.1 % of a constant SFH's Halpha)
    lam_range=(800.0, 8000.0),
    sigma_kms=50.0,          # intrinsic line dispersion
    R=1000.0,                # drawn spectra (NIRSpec medium gratings)
    r_blend=(100.0, 1000.0),
    t2="garnett92", ne_cm3=300.0, icf_n=1.0, ha_logc=41.27, ha_lowz_Z=0.002, ha_lowz_age_myr=100.0,
    cont_av_factor=1.0,
)
"""omega_feasibility/config.py's LINE_* / HA_SFR_* / SPEC_* values (2026-11-30)."""


def _log(v):
    with np.errstate(all="ignore"):
        return np.where(np.asarray(v, float) > 0, np.log10(np.asarray(v, float)), np.nan)


# ─────────────────────────────────────────────────────────────────────────────
# particle abundances (number ratios, X_H = 1 - Z - Y; SIMBA's Metallicity is gas-phase)
# ─────────────────────────────────────────────────────────────────────────────

def particle_numbers(met, metal_cols=None, atomic_mass=None):
    """met = (N, k) mass fractions (columns ``metal_cols``: Z, He, C, N, O) -> number densities per unit mass
    ``{H, C, N, O}``."""
    metal_cols = metal_cols or METAL_COLS
    am = atomic_mass or ATOMIC_MASS
    X = {k: np.asarray(met)[:, i].astype(float) for k, i in metal_cols.items()}
    return {"H": (1.0 - X["Z"] - X["He"]) / am["H"], "C": X["C"] / am["C"],
            "N": X["N"] / am["N"], "O": X["O"] / am["O"]}


# ─────────────────────────────────────────────────────────────────────────────
# the grid: its own abundance pattern, its ionisation parameter
# ─────────────────────────────────────────────────────────────────────────────

def grid_info(grid_file):
    """``(CloudyParams attributes, synthesizer version)`` of a grid file."""
    import h5py
    with h5py.File(grid_file, "r") as f:
        a = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f["CloudyParams"].attrs.items()}
        ver = f.attrs.get("synthesizer_version", "")
    return a, ver.decode() if isinstance(ver, bytes) else str(ver)


def check_grid_oh(grid_file, grid_oh="gas"):
    """Grids written by Synthesizer < 0.10 handed Cloudy the TOTAL abundances (LINES.md): warn when ``grid_oh``
    disagrees with the grid's build. Returns the build version."""
    _, ver = grid_info(grid_file)
    try:
        major, minor = (int(x) for x in ver.split(".")[:2])
    except ValueError:
        return ver
    old = (major, minor) < (0, 10)
    if old and grid_oh == "gas":
        warnings.warn(f"grid built with Synthesizer {ver}: its Cloudy runs used the TOTAL abundances; "
                      "use grid_oh='total' (the Te method otherwise reads ~+0.13 dex high on its nodes)")
    if not old and grid_oh == "total":
        warnings.warn(f"grid built with Synthesizer {ver}: its Cloudy runs used the DEPLETED abundances; "
                      "grid_oh='gas' is the consistent choice")
    return ver


def grid_pattern(grid_file, which="gas", n=400):
    """log Z -> 12 + log O/H, log C/O, log N/O of the grid's Cloudy models, ``which`` = "gas" (after depletion) or
    "total", from the reference pattern, scalings and depletion stored in CloudyParams."""
    import h5py
    from synthesizer.abundances import Abundances, depletion_models, reference_abundance_patterns
    a, _ = grid_info(grid_file)
    with h5py.File(grid_file, "r") as f:
        zg = f["axes/metallicities"][:]
    ref = getattr(reference_abundance_patterns, str(a.get("reference_abundance", "GalacticConcordance")))
    scal = {k.split(".", 1)[1]: str(v) for k, v in a.items() if k.startswith("abundance_scalings.")} or None
    dname = str(a.get("depletion_model", "None"))
    dep = None if dname in ("None", "", "none") else getattr(depletion_models, dname)(scale=float(a.get("depletion_scale", 1.0)))
    alpha = float(a.get("alpha_enhancement", a.get("alpha", 0.0)))
    logz = np.linspace(np.log10(zg.min()), np.log10(zg.max()), n)
    out = np.empty((n, 3))
    for i, lz in enumerate(logz):
        ab = Abundances(metallicity=10 ** lz, reference=ref, abundances=scal, depletion_model=dep, alpha=alpha)
        g = ab.gas if which == "gas" else ab.total
        out[i] = (12 + g["O"], g["C"] - g["O"], g["N"] - g["O"])
    return dict(logZ=logz, oh12=out[:, 0], logCO=out[:, 1], logNO=out[:, 2], params=a, which=which)


def grid_metallicity(nums, logZ_total, pat, z_match="OH"):
    """Grid log Z of each particle: the grid's O/H equal to the particle's (``z_match="OH"``) or its total Z ("Z")."""
    if z_match == "Z":
        return np.clip(logZ_total, pat["logZ"][0], pat["logZ"][-1])
    oh = 12 + _log(nums["O"] / nums["H"])
    lz = np.interp(oh, pat["oh12"], pat["logZ"])            # oh12 rises monotonically with Z on the grid
    return np.where(np.isfinite(oh), lz, pat["logZ"][0])


def grid_logU(grid_file):
    """(log age [yr], log Z) -> log U of the grid's Cloudy model: "ref" model U = U_ref (Q/Q_ref)^(1/3) (Q = the
    specific HI-ionising photon rate of the incident spectrum), otherwise the fixed U_ref."""
    import h5py
    from scipy.interpolate import RegularGridInterpolator
    a, _ = grid_info(grid_file)
    with h5py.File(grid_file, "r") as f:
        la, lzg = np.log10(f["axes/ages"][:]), np.log10(f["axes/metallicities"][:])
        lq = f["log10_specific_ionising_luminosity/HI"][:]
    lu_ref = np.log10(float(a.get("reference_ionisation_parameter", a.get("ionisation_parameter", 0.01))))
    if str(a.get("ionisation_parameter_model", "ref")) != "ref":
        return lambda lage, lz: np.full(np.broadcast(lage, lz).shape, lu_ref)
    q_ref = RegularGridInterpolator((la, lzg), lq)([[np.log10(float(a["reference_age"])),
                                                    np.log10(float(a["reference_metallicity"]))]])[0]
    rgi = RegularGridInterpolator((la, lzg), lu_ref + (lq - q_ref) / 3.0)

    def f(lage, lz):
        pts = np.column_stack([np.clip(np.ravel(lage), la[0], la[-1]), np.clip(np.ravel(lz), lzg[0], lzg[-1])])
        return rgi(pts).reshape(np.shape(lage))
    return f


# ─────────────────────────────────────────────────────────────────────────────
# Synthesizer: the emission of the particles
# ─────────────────────────────────────────────────────────────────────────────

def load_grid(name=None, grid_dir=None, lam_range=None):
    """The Synthesizer grid (default :data:`SPECTRA_DEFAULTS` ``grid``); ``lam_range`` (rest Angstrom) trims the
    wavelength axis (a spectrum build); None keeps it whole (the line stage needs it)."""
    from synthesizer.grid import Grid
    kw = {"grid_dir": grid_dir} if grid_dir else {}
    if lam_range is not None:
        from unyt import angstrom
        kw["lam_lims"] = (lam_range[0] * angstrom, lam_range[1] * angstrom)
    return Grid(name or SPECTRA_DEFAULTS["grid"], **kw)


def grid_line_set(grid, lam_range=None, require=True):
    """``(line_ids, line_lam)`` of every grid line inside ``lam_range`` (rest Angstrom); ``require`` raises when a
    line of :data:`EW_LINES` / :data:`BLEND` is not among them."""
    lo, hi = lam_range or SPECTRA_DEFAULTS["lam_range"]
    ids_all, lam_all = [str(i) for i in grid.available_lines], np.asarray(grid.line_lams, float)
    sel = (lam_all > lo) & (lam_all < hi)
    line_ids, line_lam = [i for i, s in zip(ids_all, sel) if s], lam_all[sel]
    if require:
        miss = [i for v in EW_LINES.values() for i in v if i not in line_ids] + [i for i in BLEND.values() if i not in line_ids]
        if miss:
            raise ValueError(f"lines missing from the grid in {(lo, hi)}: {miss}")
    return line_ids, line_lam


def particle_lines(grid, mass, age_myr, logZ, nthreads=1, ids=None, per_particle=True):
    """(N, len(ids)) intrinsic line luminosities [erg/s] of each particle (NebularLineEmission, fesc = 0); ``ids`` =
    grid line ids (default: :data:`LINES`, in that order); ``per_particle=False`` -> (len(ids),), their sum."""
    from unyt import Msun, yr
    from synthesizer.particle import Stars
    from synthesizer.emission_models import NebularLineEmission
    want = list(LINES.values()) if ids is None else list(ids)
    if len(mass) == 0:
        return np.zeros((0, len(want))) if per_particle else np.zeros(len(want))
    st = Stars(initial_masses=np.asarray(mass, float) * Msun, ages=np.clip(np.asarray(age_myr, float), 1e-3, None) * 1e6 * yr,
               metallicities=10 ** np.asarray(logZ, float), fesc=0.0)
    model = NebularLineEmission(grid=grid, per_particle=per_particle)
    st.get_lines(want, model, verbose=False, nthreads=nthreads)
    pl = (st.particle_lines if per_particle else st.lines)[model.label]
    got = [str(i) for i in pl.line_ids]
    lum = pl.luminosity
    lum = lum.to("erg/s") if hasattr(lum, "to") else lum   # 1.x returns L_sun-scaled unyt arrays: never trust the default
    L = np.asarray(lum, float)
    shape = (len(mass), len(got)) if per_particle else (len(got),)
    if L.shape != shape:
        raise ValueError(f"line array {L.shape}, expected {shape}")
    return L[..., [got.index(i) for i in want]]


def cn_factors(nums, lz, pat, rescale=True):
    """Per particle (C/O)_SIMBA / (C/O)_grid and (N/O)_SIMBA / (N/O)_grid at its grid metallicity ``lz``: the factors
    of its C and N lines (ones when ``rescale`` is off)."""
    if not rescale:
        return np.ones(len(lz)), np.ones(len(lz))
    co_g = np.interp(lz, pat["logZ"], pat["logCO"]); no_g = np.interp(lz, pat["logZ"], pat["logNO"])
    with np.errstate(all="ignore"):
        fC = np.nan_to_num(10 ** (_log(nums["C"] / nums["O"]) - co_g)); fN = np.nan_to_num(10 ** (_log(nums["N"] / nums["O"]) - no_g))
    return fC, fN


def line_element(line_id):
    """Grid line id 'C 3 1906.68A' -> 'C' (the element whose abundance the line scales with)."""
    return str(line_id).split()[0]


def galaxy_spectrum(grid, pat, mass, age_myr, met, line_ids, nthreads=1, z_match="OH", rescale_cn=True,
                    age_max_myr=50.0, models=None):
    """One galaxy's intrinsic spectrum (fesc = 0, no dust) -> ``(lam, L_nu stellar, L_nu nebular, line L)``.

    ``mass`` [Msun] (SIMBA has no initial masses: the current ones), ``age_myr``, ``met`` = (N, 5) Metallicity
    columns of EVERY star particle. Continuum: the grid's ``transmitted`` + ``nebular_continuum`` of all of them.
    Lines (``line_ids``, erg/s): the particles younger than ``age_max_myr`` only, each placed on the grid by
    :func:`grid_metallicity`, its C and N lines x :func:`cn_factors` (= the line stage, identical luminosities).
    ``models``: a prebuilt ``(TransmittedEmission, NebularContinuumEmission)`` pair (built here when None).
    """
    from unyt import Msun, yr
    from synthesizer.particle import Stars
    from synthesizer.emission_models import NebularContinuumEmission, TransmittedEmission
    mass, age_myr = np.asarray(mass, float), np.asarray(age_myr, float)
    nums = particle_numbers(met)
    lz = grid_metallicity(nums, _log(np.asarray(met)[:, 0]), pat, z_match=z_match)
    fC, fN = cn_factors(nums, lz, pat, rescale=rescale_cn)
    m_tr, m_nc = models or (TransmittedEmission(grid=grid, fesc=0.0), NebularContinuumEmission(grid=grid))
    st = Stars(initial_masses=mass * Msun, ages=np.clip(age_myr, 1e-3, None) * 1e6 * yr, metallicities=10 ** lz, fesc=0.0)
    st.get_spectra(m_tr, verbose=False, nthreads=nthreads); st.get_spectra(m_nc, verbose=False, nthreads=nthreads)
    ls = np.asarray(st.spectra[m_tr.label].lnu.to("erg/s/Hz"), float)
    ln = np.asarray(st.spectra[m_nc.label].lnu.to("erg/s/Hz"), float)
    el = np.array([line_element(i) for i in line_ids])
    jj = np.flatnonzero(age_myr < age_max_myr)
    L = np.zeros(len(line_ids))
    if len(jj):   # the young particles, three times: plain masses, x fC (C lines), x fN (N lines)
        for w, sel in ((1.0, ~np.isin(el, ["C", "N"])), (fC[jj], el == "C"), (fN[jj], el == "N")):
            if sel.any():
                L[sel] = particle_lines(grid, mass[jj] * w, age_myr[jj], lz[jj], ids=np.asarray(line_ids)[sel],
                                        per_particle=False, nthreads=nthreads)
    return np.asarray(grid.lam, float), ls, ln, L


# ─────────────────────────────────────────────────────────────────────────────
# pure numpy: what an observer measures, and the drawn spectrum
# ─────────────────────────────────────────────────────────────────────────────

def lnu_to_llam(lam, lnu):
    return lnu * C_AA / lam ** 2


def _win(lam, lo, hi):
    return (lam >= lo) & (lam <= hi)


def fwhm_aa(lam0, R, sigma_kms=50.0):
    """FWHM [Angstrom] of a line at lam0: the instrument resolution R in quadrature with the intrinsic dispersion."""
    return lam0 * np.sqrt((1.0 / R) ** 2 + (2.3548 * sigma_kms / C_KMS) ** 2)


def blend_ratio(line_lam, L, target, R, line_ids, sigma_kms=50.0):
    """Flux of the other lines inside +-1 FWHM of the target line over the target's own flux there (Gaussians)."""
    from scipy.special import erf
    i = line_ids.index(target)
    lo = line_lam[i] - fwhm_aa(line_lam[i], R, sigma_kms); hi = line_lam[i] + fwhm_aa(line_lam[i], R, sigma_kms)
    sig = fwhm_aa(line_lam, R, sigma_kms) / 2.3548
    frac = 0.5 * (erf((hi - line_lam) / (np.sqrt(2) * sig)) - erf((lo - line_lam) / (np.sqrt(2) * sig)))
    w = L * frac
    return float((w.sum() - w[i]) / w[i]) if w[i] > 0 else np.nan


def measure(lam, ls, ln, line_lam, L, line_ids, r_blend=(100.0, 1000.0), sigma_kms=50.0):
    """One galaxy: lam [A], stellar / nebular continuum L_nu [erg/s/Hz], line luminosities L [erg/s] -> dict of
    M_UV (1450-1550 A), beta (Calzetti windows), EW0 of :data:`EW_LINES` (vs the median continuum within
    +-50 A), xi_ion, the Balmer jump, the nebular share at 1500 / 5000 A and the blending of :data:`BLEND` at each
    resolution of ``r_blend``."""
    cont = ls + ln
    cl = lnu_to_llam(lam, cont)
    out = {}
    with np.errstate(all="ignore"):
        uv = _win(lam, *UV_WINDOW)
        l1500 = cont[uv].mean()
        out["log_lnu1500"] = np.log10(l1500) if l1500 > 0 else np.nan
        out["muv"] = -2.5 * np.log10(l1500 / (4 * np.pi * (10 * PC_CM) ** 2)) - 48.60 if l1500 > 0 else np.nan
        bw = np.zeros(lam.size, bool)
        for lo, hi in BETA_WINDOWS:
            bw |= _win(lam, lo, hi)
        bw &= cl > 0
        out["beta"] = float(np.polyfit(np.log10(lam[bw]), np.log10(cl[bw]), 1)[0]) if bw.sum() > 10 else np.nan
        idx = {k: i for i, k in enumerate(line_ids)}
        for name, ids in EW_LINES.items():
            ew = 0.0
            for lid in ids:
                c0 = np.median(cl[_win(lam, line_lam[idx[lid]] - EW_HALF, line_lam[idx[lid]] + EW_HALF)])
                ew += L[idx[lid]] / c0 if c0 > 0 else np.nan
            out[f"ew_{name}"] = ew
            out[f"log_ew_{name}"] = np.log10(ew) if ew > 0 else np.nan
        lha = L[idx["H 1 6562.80A"]]
        out["log_xi_ion"] = np.log10(lha / CASE_B_HA) - np.log10(l1500) if (lha > 0 and l1500 > 0) else np.nan
        b, r = cont[_win(lam, *BJ_BLUE)].mean(), cont[_win(lam, *BJ_RED)].mean()
        out["log_bj"] = np.log10(b / r) if (b > 0 and r > 0) else np.nan
        out["f_neb_1500"] = ln[uv].sum() / cont[uv].sum() if cont[uv].sum() > 0 else np.nan
        w5 = _win(lam, 4950.0, 5050.0)
        out["f_neb_5000"] = ln[w5].sum() / cont[w5].sum() if cont[w5].sum() > 0 else np.nan
        for name, lid in BLEND.items():
            for R in r_blend:
                out[f"blend_{name}_R{int(R)}"] = blend_ratio(line_lam, L, lid, R, line_ids, sigma_kms)
    return out


def render(lam_out, lam, lnu, line_lam, L, R, sigma_kms=50.0, igm=True, line_ids=None):
    """Rest-frame L_lambda [erg/s/A] on lam_out of n galaxies at resolution R -> (continuum, lines), each
    (n, len(lam_out)).

    ``lnu`` (n, nlam) continuum L_nu on ``lam``; ``L`` (n, nlines) line luminosities. The continuum is smoothed
    with a Gaussian of FWHM lam / R (on a uniform ln(lambda) grid); each line is a Gaussian of
    :func:`fwhm_aa`. ``igm``: no flux blueward of Lyalpha and no Lyalpha line (the z > 6 IGM)."""
    from scipy.ndimage import gaussian_filter1d
    lnu, L = np.atleast_2d(lnu).astype(float), np.atleast_2d(L).astype(float)   # stored float32: L_lambda overflows it
    step = np.min(np.diff(np.log(lam)))
    u = np.arange(np.log(lam[0]), np.log(lam[-1]), step)
    cl = lnu_to_llam(lam, lnu)
    cu = np.vstack([np.interp(u, np.log(lam), c) for c in cl])
    cu = gaussian_filter1d(cu, (1.0 / (2.3548 * R)) / step, axis=1, mode="nearest")
    cont = np.vstack([np.interp(np.log(lam_out), u, c) for c in cu])
    keep = (line_lam > lam_out[0] - 50) & (line_lam < lam_out[-1] + 50)
    if igm and line_ids is not None:
        keep &= np.array([i != LYA_ID for i in line_ids])
    sig = fwhm_aa(line_lam[keep], R, sigma_kms) / 2.3548
    P = np.exp(-0.5 * ((lam_out[None, :] - line_lam[keep, None]) / sig[:, None]) ** 2) / (np.sqrt(2 * np.pi) * sig[:, None])
    lines = L[:, keep] @ P
    if igm:
        cont[:, lam_out < LYA] = 0.0; lines[:, lam_out < LYA] = 0.0
    return cont, lines


def calzetti_k(lam_aa):
    """Calzetti et al. (2000) k(lambda), R_V = 4.05 (extrapolated linearly in 1/lambda below 0.12 um)."""
    x = np.asarray(lam_aa, float) / 1e4
    k = np.where(x >= 0.63, 2.659 * (-1.857 + 1.040 / x) + 4.05,
                 2.659 * (-2.156 + 1.509 / x - 0.198 / x ** 2 + 0.011 / x ** 3) + 4.05)
    return np.clip(k, 0, None)


def observed_frame(lam_obs_um, z, lam, lnu, line_lam, L, R, av=0.0, cont_av_factor=1.0, sigma_kms=50.0,
                   igm=True, line_ids=None, cosmology=None):
    """Observed-frame f_lambda [erg/s/cm2/A] on ``lam_obs_um`` of n galaxies placed at redshift ``z``: the
    :func:`render` spectrum, a Calzetti screen (``av`` on the lines, ``cont_av_factor`` x ``av`` on the
    continuum), divided by 4 pi d_L^2 (1 + z). ``cosmology`` default: SIMBA's (H0 = 68, Om0 = 0.3, Ob0 = 0.048)."""
    from astropy.cosmology import FlatLambdaCDM
    cosmology = cosmology or FlatLambdaCDM(H0=68.0, Om0=0.3, Ob0=0.048)
    lam_rest = np.asarray(lam_obs_um, float) * 1e4 / (1 + z)
    c, l = render(lam_rest, lam, lnu, line_lam, L, R, sigma_kms=sigma_kms, igm=igm, line_ids=line_ids)
    av = float(av) if np.isfinite(av) else 0.0
    k = calzetti_k(lam_rest) / 4.05
    t = c * 10 ** (-0.4 * k * av * cont_av_factor) + l * 10 ** (-0.4 * k * av)
    dl = cosmology.luminosity_distance(z).to("cm").value
    return t / (4 * np.pi * dl ** 2 * (1 + z))


# ─────────────────────────────────────────────────────────────────────────────
# PyNeb: the observer's line diagnostics
# ─────────────────────────────────────────────────────────────────────────────

_ATOMS = {}


def atoms():
    """The PyNeb atoms of :func:`diagnostics` (built once; O III with 6 levels for OIII]1661,1666)."""
    if not _ATOMS:
        import pyneb as pn
        pn.log_.level = 0
        for el, ion in (("O", 2), ("O", 3), ("C", 3), ("N", 2), ("N", 3), ("N", 4), ("S", 2)):
            _ATOMS[f"{el}{ion}"] = pn.Atom(el, ion)
        # OIII]1661,1666 come from the 5S2 level: the default 5-level O III data do not have it
        pn.atomicData.setDataFile("o_iii_atom_FFT04.dat"); pn.atomicData.setDataFile("o_iii_coll_AK99.dat")
        _ATOMS["O3uv"] = pn.Atom("O", 3, NLevels=6)
        pn.atomicData.resetDataFileDict()
    return _ATOMS


def t2_from_t3(t3, method="garnett92"):
    """Te(O+) / 1e4 K from Te(O2+) / 1e4 K: "garnett92" (0.7 t3 + 0.3) or "izotov06" (intermediate-Z branch)."""
    if method == "izotov06":
        return -0.744 + t3 * (2.338 - 0.610 * t3)
    return 0.7 * t3 + 0.3


def diagnostics(L, ne_cm3=300.0, t2="garnett92", icf_n=1.0, ha_logc=41.27):
    """L = {key of :data:`LINES`: (ngal,) intrinsic luminosities} -> the line-based measurements of each galaxy:
    ne([SII]), Te(O2+) ([OIII]4363), Te(O+) (:func:`t2_from_t3`), 12 + log O/H, log C/O (ICF = 1), log N/O optical
    and UV, O32 / R3 / R23 / Ne3O2 / Ha-Hb and log SFR(Halpha) = log L(Ha) - ``ha_logc``."""
    A = atoms()
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hb = L["Hb"]
        ok = (hb > 0) & (L["O3_4363"] > 0) & (L["O3_5007"] > 0)
        o3 = L["O3_4959"] + L["O3_5007"]; o2 = L["O2_3726"] + L["O2_3729"]
        r_te = np.where(ok, o3 / L["O3_4363"], np.nan)
        r_ne = np.where(L["S2_6716"] > 0, L["S2_6731"] / L["S2_6716"], np.nan)
        ne = np.full(len(hb), ne_cm3)
        te = np.full(len(hb), np.nan)
        for _ in range(3):   # Te <-> ne
            te = np.atleast_1d(A["O3"].getTemDen(r_te, den=ne, to_eval="(L(4959)+L(5007))/L(4363)")).astype(float)
            n_new = np.atleast_1d(A["S2"].getTemDen(r_ne, tem=np.where(np.isfinite(te), te, 1.5e4),
                                                    to_eval="L(6731)/L(6716)")).astype(float)
            ne = np.where(np.isfinite(n_new) & (n_new > 0), n_new, ne_cm3)
        te2 = t2_from_t3(te / 1e4, t2) * 1e4
        hbn = lambda v: np.where(hb > 0, 100 * v / hb, np.nan)  # noqa: E731
        ab = lambda atom, r, t, expr: np.atleast_1d(A[atom].getIonAbundance(  # noqa: E731
            int_ratio=r, tem=t, den=ne, to_eval=expr, Hbeta=100)).astype(float)
        op = ab("O2", hbn(o2), te2, "L(3726)+L(3729)")
        opp = ab("O3", hbn(o3), te, "L(4959)+L(5007)")
        opp_uv = ab("O3uv", hbn(L["O3_1661"] + L["O3_1666"]), te, "L(1661)+L(1666)")
        cpp = ab("C3", hbn(L["C3_1907"] + L["C3_1909"]), te, "L(1907)+L(1909)")
        n_p = ab("N2", hbn(L["N2_6584"]), te2, "L(6584)")
        n_pp = ab("N3", hbn(L["N3_1750"]), te, "L(1750)")          # the single 1749.67 component (LINES.md)
        n_ppp = ab("N4", hbn(L["N4_1486"]), te, "L(1486)")
        out = dict(
            ne_s2=ne, te_o3=te, te_o2=te2, te4_o3=te / 1e4,
            oh12_te=12 + _log(op + opp),
            logCO_icf1=_log(cpp / opp_uv),
            logNO_opt=_log(n_p / op * icf_n),
            logNO_uv=_log((n_pp + n_ppp) / opp_uv * icf_n),
            log_O32=_log(L["O3_5007"] / o2), log_R3=_log(L["O3_5007"] / hb), log_R23=_log((o3 + o2) / hb),
            log_Ne3O2=_log(L["Ne3_3869"] / o2), log_HaHb=_log(L["Ha"] / hb),
            log_sfr_ha=_log(L["Ha"]) - ha_logc,
        )
    return out


def icf_c(logU, coeffs, urange=None):
    """log ICF(C) = polyval(coeffs, log U), log U clipped to the calibration range ``urange`` (no extrapolation of
    the polynomial); ``coeffs`` None -> 0 (ICF = 1)."""
    lu = np.asarray(logU, float)
    if coeffs is None:
        return np.zeros_like(lu)
    return np.polyval(coeffs, np.clip(lu, *urange) if urange is not None else lu)


# ─────────────────────────────────────────────────────────────────────────────
# calibrations on the grid itself: the nodes test, ICF(C)(log U), the low-Z Halpha constant
# ─────────────────────────────────────────────────────────────────────────────

def grid_nodes_test(grid, max_age_myr=10.0, zmin=1e-4, zmax=0.014, grid_oh="gas", **diag_kw):
    """Every grid node (age <= max_age_myr, zmin <= Z <= zmax) as a single particle through the whole chain -> one
    row per node: the :func:`diagnostics`, the grid's input O/H (gas and total), C/O, N/O (of ``grid_oh``) and log U."""
    import h5py
    import pandas as pd
    gf = grid.grid_filename
    with h5py.File(gf, "r") as f:
        ages, zs = f["axes/ages"][:], f["axes/metallicities"][:]
    A, Z = np.meshgrid(ages[ages <= max_age_myr * 1e6], zs[(zs >= zmin) & (zs <= zmax)], indexing="ij")
    A, Z = A.ravel(), Z.ravel()
    Lp = particle_lines(grid, np.full(len(A), 1e5), A / 1e6, np.log10(Z))
    d = pd.DataFrame(diagnostics({k: Lp[:, j] for j, k in enumerate(LINES)}, **diag_kw))
    d.insert(0, "logZ", np.log10(Z)); d.insert(0, "age_myr", A / 1e6)
    d["logU"] = grid_logU(gf)(np.log10(A), np.log10(Z))
    for which in ("gas", "total"):
        p = grid_pattern(gf, which=which)
        d[f"oh12_in_{which}"] = np.interp(d.logZ, p["logZ"], p["oh12"])
    pat = grid_pattern(gf, which=grid_oh)   # the C/O, N/O the C/N rescaling uses
    d["logCO_in"] = np.interp(d.logZ, pat["logZ"], pat["logCO"]); d["logNO_in"] = np.interp(d.logZ, pat["logZ"], pat["logNO"])
    return d


def calibrate_icf_c(nodes, deg=2, coeffs=None, urange=None):
    """ICF(C)(log U) in the manner of Berg+19: log [(C/O)_in / (C2+/O2+)_lines] vs log U fitted on the grid nodes
    -> ``(coeffs, source, logU range)``; given ``coeffs`` (e.g. published ones) are returned as they are."""
    if coeffs is not None:
        return list(map(float, coeffs)), "given", (list(urange) if urange else None)
    ok = np.isfinite(nodes.logU) & np.isfinite(nodes.logCO_icf1)
    c = np.polyfit(nodes.logU[ok], (nodes.logCO_in - nodes.logCO_icf1)[ok], deg)
    return [float(v) for v in c], "grid", [float(nodes.logU[ok].min()), float(nodes.logU[ok].max())]


def ha_calibration(grid, Z=0.002, age_myr=100.0, n=2000):
    """log [L(Ha) / SFR] [erg/s per Msun/yr] of a constant SFR on the grid at metallicity Z over ``age_myr``."""
    ages = (np.arange(n) + 0.5) * age_myr / n
    Lp = particle_lines(grid, np.full(n, 1e5), ages, np.full(n, np.log10(Z)))
    sfr = n * 1e5 / (age_myr * 1e6)
    return float(np.log10(Lp[:, list(LINES).index("Ha")].sum() / sfr))
