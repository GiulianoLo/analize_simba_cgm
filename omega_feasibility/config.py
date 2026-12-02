"""Knobs of the OMEGA feasibility check (one place; edit here, not in the scripts).

Snapshots were chosen from the snapshot headers (2026-11-17), identical in m100n1024 and m25n512:
    026 z=7.963 | 030 z=7.054 | 036 z=5.930 (035 is z=6.100) | 129 z=0.406
"""
# NOTE: imported by lines.py inside the Synthesizer env too: keep this module free of simbanator imports.
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# simbanator config names -> full run names (figures use the full names)
SIMS = {"cis25": "m25n512", "cis100": "m100n1024"}

# target redshift -> snapshot (headers, see above)
HIGHZ_SNAPS = {8: 26, 7: 30, 6: 36}
LOWZ_SNAP = 129
# progenitor tracks (figure a): walked down to TRACK_SNAP_MIN (026 = z 7.963; links exist in both boxes
# down to 022 = z 9.033 if ever needed); markers with the 16-84 % scatter at the snapshots nearest TRACK_MARK_Z
TRACK_SNAP_MIN = 26
TRACK_MARK_Z = (8, 6, 2, 1, 0.4)
SFR_FLOOR = 10 ** -2.5     # Msun/yr: SFR = 0 (below resolution) is drawn at this floor in the SFR row

# resolution
N_STAR_MIN = 30            # star particles
N_YOUNG_MIN = 5            # star particles younger than T_YOUNG_MYR
T_YOUNG_MYR = 10.0
T_SFR_MYR = (10.0, 100.0)  # archaeological SFR windows
RES_FRACTION = 0.8         # a mass bin is "resolved" when >= this fraction of its galaxies pass
MASS_BIN_DEX = 0.25

# z~0.4 quiescent sample (selection.quenched_sample, without the m25 gas / dust cuts)
Q_MASS_FLOOR = 10.0        # log M*
Q_PASSIVE_FACTOR = 0.2     # sSFR < 0.2 / t_H  (the QT threshold of the quench finder)
# compact vs disky: stellar concentration C = r80/r20 (caesar radii), median split per box
CLASS_SPLIT = "median"

# solar reference: Asplund et al. 2009 (photospheric), number ratios
SOLAR = {"OH12": 8.69, "logCO": 8.43 - 8.69, "logNO": 7.83 - 8.69}
# SIMBA PartType0/Metallicity columns (Dave+19): Z, He, C, N, O, Ne, Mg, Si, S, Ca, Fe
METAL_COLS = {"Z": 0, "He": 1, "C": 2, "N": 3, "O": 4}
ATOMIC_MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}

# observations (only from the user's file; nothing is typed in by hand)
OBS_CSV = os.environ.get("OMEGA_OBS_CSV", os.path.join(REPO, "omega_obs_z6-8.csv"))
OBS_COLUMNS = {  # our name -> column of the OMEGA table
    "id": "msaid", "z": "z", "logMstar": "logMstar", "logSFR": "logSFR_Ha",
    "OH12": "OH12_direct", "logCO": "logCO", "logNO": "logNO", "logNO_limit": "logNO_limit",
}
OBS_DZ_MATCH = 0.5   # an observed point is compared with the snapshot of the nearest target z if |dz| < this
KDE_FRACTION = 0.95  # "inside the SIMBA locus" = inside the 95 % KDE contour of the resolved analogues
KDE_NMIN = 10        # fewer resolved analogues than this -> no contour, overlap not computed

# forward tracking of the OMEGA analogues (forward.py)
K_MATCH = 10               # resolved analogues per OMEGA galaxy (nearest in log M*, log SFR10, O/H)
MATCH_ERR_FLOOR = 0.1      # dex: floor of the OMEGA errors used to scale the match distance
FORWARD_SNAP_MAX = 151     # z = 0
# critical points: SFR peak (3-snapshot running median, as the library's peak helper), SFT / QT / post-QT H2
# minimum (histories.events.build_stage_records, smooth_window=1, SFR = 0 not counted), AGN ignition =
# first time the BHAR reaches AGN_IGN_FRAC x its pre-QT peak (agn.ignition_time; the whole track
# when there is no QT), jet onset = first snapshot with w_jet >= JET_ON_W (agn.jet_weight, accreting BHs)
EVENTS = ["sf_peak", "agn_ign", "jet_on", "sft", "qt", "gas_min"]   # time order (legend and rows)
AGN_IGN_FRAC = 0.5
JET_ON_W = 0.5

# Synthesizer nebular lines of the high-z analogues (lines.py; method and checks in LINES.md): line-based SFR and
# abundances, measured the way OMEGA measures them. Stage "stars" of build_catalogue.py (pd39) dumps the star
# particles younger than LINE_AGE_MAX_MYR of every galaxy with >= N_STAR_MIN stars; lines.py --stage lines runs in
# the Synthesizer env (cosmos-synthesizer 1.3.1, Python >= 3.10, see submit_lines.sh); --stage figures in pd39.
LINE_AGE_MAX_MYR = 50.0    # older particles carry < 0.1 % of the Halpha of a constant SFH (checked on the grid)
# Chabrier 0.1-300 (SIMBA's IMF), BPASS 2.2.1 binaries, Cloudy c23.01, "ref" U model, n_H = 316 cm^-3, Jenkins
# depletion F* = 0.5. Data-service release 239, built with Synthesizer 1.0.2 (2026-06-29), which hands Cloudy the
# DEPLETED abundances. The older release 168 (no "-resolution0p05", Synthesizer 0.8.5b1) handed Cloudy the TOTAL
# abundances: with it, set LINE_GRID_OH = "total" (lines.py warns).
LINE_GRID = "bpass-2.2.1-bin_chabrier03-0.1,300.0_cloudy-c23.01-sps-resolution0p05"
LINE_GRID_DIR = os.environ.get("SYNTHESIZER_GRID_DIR")   # None -> Synthesizer's default grid directory
# each particle is put on the grid at the metallicity whose Cloudy O/H equals the particle's own O/H ("OH"), or at
# its total Z ("Z"); the C and N lines are then scaled by (C/O)_SIMBA / (C/O)_grid and (N/O)_SIMBA / (N/O)_grid of
# the particle (trace-element approximation), so the line ratios carry SIMBA's own abundance pattern. SIMBA's
# Metallicity is gas-phase (dust is a separate field; checked 2026-11-18), as is the grid's "gas" pattern.
LINE_Z_MATCH = "OH"
LINE_RESCALE_CN = True
LINE_GRID_OH = "gas"       # "gas" (depleted, what Cloudy saw for grids from Synthesizer >= 0.10) or "total"
# line diagnostics (PyNeb). Lines are intrinsic (no dust): compared with OMEGA's dust-corrected quantities.
#   ne from [SII]6731/6716 (LINE_NE_CM3 when not finite); Te(O2+) from [OIII]4363/(4959+5007); Te(O+) from Te(O2+)
#   (LINE_T2: "garnett92" t2 = 0.7 t3 + 0.3, or "izotov06" intermediate-Z branch; the grid has no [OII]7320,7330)
#   O/H = O+/H+ + O2+/H+
#   C/O = C2+/O2+ (CIII]1907,1909 / OIII]1661,1666) x ICF(C): "icf1" = 1, and "icfU" = a log U-dependent ICF in the
#         manner of Berg+19, log ICF = polyval(LINE_ICF_C_COEFFS, log U). LINE_ICF_C_COEFFS = None calibrates it on
#         the grid's own nodes (ages <= 10 Myr: input C/O over line C2+/O2+, quadratic in log U); give published
#         coefficients (highest power first) to use those instead. SIMBA's log U = the Hbeta-weighted U of the
#         particles (grid "ref" model, U ~ Q^1/3). The grid's U only spans log U -2.6 to -2.0: the grid ICF is
#         applied with log U clipped to its calibration range (no extrapolation)
#   N/O = "opt": N+/O+ ([NII]6584 / [OII]3726,3729, Te(O+));  "uv": (N2+ + N3+)/O2+ (NIII]1750 + NIV]1486 over
#         OIII]1661,1666, Te(O2+)); x LINE_ICF_N. The grid's NIII]1750 is the single 1749.67 component (checked on
#         the nodes: treated as the blend it misses the input N/O by 0.3-0.4 dex)
LINE_T2 = "garnett92"
LINE_NE_CM3 = 300.0
LINE_ICF_C_COEFFS = None
LINE_ICF_C_URANGE = None   # (lo, hi) log U validity of LINE_ICF_C_COEFFS; log U is clipped to it
LINE_ICF_N = 1.0
# OMEGA: the N/O method per galaxy is the obs column NO_method ("optical" / "uv"); blank -> "optical" below
# NO_METHOD_ZSPLIT, "uv" above ([NII]6584 leaves G395M at z > 7.1). OBS_CO_APPLY_ICF = True multiplies OMEGA's C/O by
# the same ICF(log U) at OMEGA's log U (only if OMEGA's logCO is C2+/O2+ without an ICF).
NO_METHOD_ZSPLIT = 7.1
OBS_CO_APPLY_ICF = False
# SFR(Halpha) = L(Halpha) / 10**HA_SFR_LOGC [erg/s]: 41.27 = Kennicutt & Evans 2012 (to be confirmed against OMEGA).
# Second calibration "bpass": the same grid's constant-SFR L(Ha)/SFR at Z = HA_SFR_LOWZ_Z over HA_SFR_LOWZ_AGE_MYR
# (computed in the lines stage, stored in omega_lines_meta.json).
HA_SFR_LOGC = 41.27
HA_SFR_LOWZ_Z = 0.002      # ~0.14 Z_sun (Z_sun = 0.0142)
HA_SFR_LOWZ_AGE_MYR = 100.0

# Synthesizer spectra of the same galaxies (spectra.py; LINES.md, "The spectra"): input = EVERY star particle
# (build_catalogue --stages allstars). Per galaxy, intrinsic (fesc = 0, no dust):
#   stellar continuum = grid "transmitted", nebular continuum = grid "nebular_continuum" (all stars, current masses),
#   lines = every grid line in SPEC_LAM_RANGE, C and N lines rescaled to the particle's C/O, N/O (as lines.py).
# Lines are kept apart from the continuum and added back as Gaussians when the spectrum is drawn: intrinsic width
# SPEC_SIGMA_KMS plus the instrument resolution R. Spectra arrays are stored for the SPEC_STORE galaxies
# ("resolved": resolved star-forming centrals + every forward-matched analogue; "all"); measurements for all.
SPEC_LAM_RANGE = (800.0, 8000.0)   # rest Angstrom (NIRSpec 0.6-5.3 um at z 5.9-8.3, plus Halpha / [SII])
SPEC_STORE = "resolved"
SPEC_SIGMA_KMS = 50.0              # intrinsic line dispersion
SPEC_R = 1000.0                    # drawn spectra (NIRSpec G140M / G235M / G395M ~ 1000)
SPEC_R_BLEND = (100.0, 1000.0)     # resolutions of the blending test ([OIII]4363 vs Hgamma, [NII]6584 vs Halpha)
# dust for the observed-frame analogue spectra only (measurements are intrinsic): Calzetti+00 with each OMEGA
# galaxy's AV on the lines; the continuum gets SPEC_CONT_AV_FACTOR x AV (1.0 = same screen; 0.44 = Calzetti's
# stellar / nebular ratio). OMEGA's MUV is dust-corrected the same way before it is compared with SIMBA's intrinsic.
SPEC_CONT_AV_FACTOR = 1.0

N_BOOT = 2000
SEED = 7


def out_dir(sim):
    d = os.path.join(REPO, "output", sim, "omega_feasibility")
    os.makedirs(d, exist_ok=True)
    return d


def combined_dir():
    d = os.path.join(REPO, "output", "omega_feasibility")
    os.makedirs(d, exist_ok=True)
    return d
