"""Shared setup of the m25 pipeline notebooks (powderday_flux_quenched_m25 Parts 0 + 0b, 2026-12-01).

The knobs live in ``params.toml [common]`` (read here) and each notebook's own section. This module holds what
Part 0 DERIVED from them (simulation handle, aperture ladder, regions, sightlines, run layout, output tree) and the
Part 0b helpers, so every notebook of the chain starts with::

    from simbanator.io import params
    globals().update(params.load("pipeline", "<notebook>"))
    from _m25 import *

Changes against Part 0: the Part 1 knobs (TRACK_AGE_FRAC, ANCHOR_END_OVERRIDE, CORRUPT_SNAPS, BUILD_MULTI_Z,
BUILD_BH) are gone with Part 1 (the histories are the G4 anchor_histories job now); ANCHOR_SNAPS = {z_target: snap}
replaces Part 1's anchor table; ``anchor_row0`` (Part 8 only, on the old per-anchor histories) is not ported;
``make_seds()`` builds the Part 5 MakeSED handles that Parts 6-7 need.
"""
import os
import gc
import glob
import json
import re
import subprocess
import warnings
import numpy as np
import h5py
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.table import Table, vstack, join
from astropy import units as u
from astropy.cosmology import Planck15 as COSMO   # matches the quenching machinery

from simbanator.io import output_dir, data_file, z_tag, align_to_rows, tagged_path, float_column, products, params
from simbanator.io.simba import Simulation
from simbanator.io.config import config_path
from simbanator.agn import xray_coupling
from simbanator.selection import quenched_sample, sf_controls, dusty_from_av
from simbanator.particles import cutouts
from simbanator.particles.frames import sightline_unit_vectors, projected_radius
from simbanator.rt.outputs import grid_centres
from simbanator.plotting import save_figure

globals().update(params.load("pipeline", "common", show=False))

# ── simulation ────────────────────────────────────────────────────────────────
try:
    sim = Simulation(SIM_NAME)
except KeyError as e:
    raise KeyError(
        f"'{SIM_NAME}' is not registered in {config_path()} on this machine.\n"
        "Register it once (adjust paths to where the 25 Mpc snapshots+catalogs live):\n"
        "  from simbanator.io.config import add_simulation\n"
        "  add_simulation('cis25', data_dir='<...>/SIMBA_25/s25',\n"
        "                 catalog_dir='<...>/SIMBA_25/s25/Groups',\n"
        "                 file_format='m25n512_{snap:03d}.hdf5')\n"
        "then add \"snap_z_map\": \"zsnap_map_caesar_box100.txt\" to that entry "
        "(SIMBA boxes share the snapshot schedule)."
    ) from e
if sim.scale_factors is None:
    raise ValueError(f"'{SIM_NAME}' config has no snap_z_map — add "
                     f'"snap_z_map": "zsnap_map_caesar_box100.txt" to its entry in {config_path()}')

# filtered-particle filename prefix (Stage 0 == Stage 1, never let them drift)
PARTICLE_PREFIX = sim.file_format.split("_{")[0]        # 'm25n512'

# the anchors: the snapshot nearest each TARGET_REDSHIFTS entry (Part 1's anchor table, without the track ends)
_sall, _zall = [], []
for _s in range(0, 152):
    try:
        _zv = float(sim.get_z_from_snap(_s))
    except Exception:
        continue
    if np.isfinite(_zv) and _zv >= 0:
        _sall.append(_s); _zall.append(_zv)
_sall, _zall = np.asarray(_sall), np.asarray(_zall)
ANCHOR_SNAPS = {float(_zt): int(_sall[np.argmin(np.abs(_zall - _zt))]) for _zt in TARGET_REDSHIFTS}

# ── AGN / coupling (the rejected coupling-class division keeps its columns) ──
# agn.xray_coupling arguments; D2 (2026-10-22): a BH with f_Edd = 0 is dormant (w_jet = 0, it was 1)
XCOUP = dict(gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH, jet_fedd=JET_FEDD)
GYR = 1e9
AGN_CLASSIFIERS = {"quench_window": "qw", "pre_jet": "pj", "pre_threshold": "pt"}   # name -> column / path tag
CLASS_TAG = AGN_CLASSIFIERS[AGN_CLASSIFIER]

# ── apertures (MUST match SED_APERTURE_* in simbanator/sed/parameters_master*.py) ──
APERTURE_RADII_KPC = np.geomspace(AP_MIN_KPC, AP_MAX_KPC, N_AP)
# central -> outskirts; ALL rungs are extracted (nominal labels, true radii above)
WANTED_AP_IDX = list(range(N_AP))
APERTURE_LABELS = [f"ap{t:g}kpc" for t in TARGET_AP_KPC]
# annulus edges between consecutive rungs; the OUTER rung names the annulus
# (ann1kpc = the 0->1 kpc disc == ap1kpc) — shared by Parts 4b/4c/7a/7c/7f
R_EDGES = np.concatenate([[0.0], APERTURE_RADII_KPC])   # [pkpc]
ANNULUS_LABELS = [l.replace("ap", "ann") for l in APERTURE_LABELS]

# ── the 3 broad CIGALE regions (2026-08-15) — Parts 7b2/7c/7d/7e/7f/8e ──
# Fluxes/luminosities/truth masses come from DIFFERENCING the cumulative rungs (ap_out − ap_in — exact: the rungs
# are cumulative and filter convolution is linear); SFHs and stellar truth come from the projected-radius mask
# r_in < R <= r_out per sightline. core+outskirt are the science; cgm is fitted best-effort and allowed to fail.
REGION_DEFS = {                          # radii in projected pkpc
    "core":     dict(r_in=0.0,                   r_out=APERTURE_RADII_KPC[1],
                     ap_in=None,      ap_out="ap3kpc",   ap_idx=(None, 1)),
    "outskirt": dict(r_in=APERTURE_RADII_KPC[1], r_out=APERTURE_RADII_KPC[3],
                     ap_in="ap3kpc",  ap_out="ap32kpc",  ap_idx=(1, 3)),
    "cgm":      dict(r_in=APERTURE_RADII_KPC[3], r_out=APERTURE_RADII_KPC[4],
                     ap_in="ap32kpc", ap_out="ap100kpc", ap_idx=(3, 4)),
}
REGION_LABELS = list(REGION_DEFS)        # ["core", "outskirt", "cgm"]

# ── viewing angles (MUST match THETA/PHI in the parameter masters) ──
N_INCL = len(THETA_DEG)
INCL_LABELS = [f"i{t:g}p{p:g}" for t, p in zip(THETA_DEG, PHI_DEG)]   # i0p0, i45p90, ...
NHAT = sightline_unit_vectors(THETA_DEG, PHI_DEG)      # LOS unit vectors

# ── powderday run layout (same conventions as test_powderday.ipynb) ──────────
# '+' not os.path.join: with GVFS_BASE='' this must stay ABSOLUTE (see test_powderday)
REMOTE_HOME = GVFS_BASE + "/mnt/home/glorenzon/analize_simba_cgm"

hydro_dir_base = str(output_dir(sim.name, 'filtered_particles'))
selection_file = 'selection_m25_quenched'                  # MakeSED appends '.h5'
sed_output_dir = os.path.join(REMOTE_HOME, 'output', sim.name, 'sed_quenched_regions')

# 2026-08-18: the selection is homogeneous — ALL three arms stage EVERY source (Q + SF, all anchors)
RUNS = {
    'dust_on':  dict(run_tag='dusty_simdust', paramf='parameters_master.py'),
    'dust_off': dict(run_tag='nodust_1e-12',  paramf='parameters_master-nodust.py'),
    # dust_on + AGN point sources (BH_SED=True, Hopkins+2007 template, BH_var=False:
    # L_bol = 0.1*BH_Mdot*c^2 from the SIMBA accretion rates). Needs PartType5 in the
    # Stage-0 cutouts (Part 4 extracts PartType5 for every source since 2026-08-14).
    'agn_on':   dict(run_tag='dusty_simdust_agn', paramf='parameters_master-agn.py'),
}

# ── output tree (unchanged paths: the products already on the cluster stay where they are) ──
OUT      = str(output_dir(SIM_NAME))
SFHDIR   = os.path.join(OUT, "caesar_sfh")
TABLEDIR = os.path.join(OUT, "tables")
PLOTDIR  = os.path.join(OUT, "plots", "powderday_quenched" + ("" if AGN_CLASSIFIER == "quench_window" else f"_{CLASS_TAG}"))
CATDIR   = os.path.join(OUT, "sed_aperture_catalogs")
for _d in (TABLEDIR, PLOTDIR, CATDIR):
    os.makedirs(_d, exist_ok=True)
SELECTION_FITS = str(products.path("powderday_selection", sim=SIM_NAME))

# ── CIGALE tree (Parts 7b2-7f) ──
CIGALE_DIR   = os.path.join(CATDIR, "cigale")   # CIGALE input files (Part 7b2)
# Part 7d writes the 3-region runs under RUN_BASE_REG; RUN_BASE / cigale_runs_pinned are the superseded trees
RUN_BASE     = os.path.join(OUT, "cigale_runs")
RUN_BASE_REG = os.path.join(OUT, "cigale_runs_regions")


# ═════════ Part 0b — shared helpers ═════════
def load_selection():
    """SELECTION_FITS (written by m25_selection) -> (table, snap array, gal_id array)."""
    return products.read_selection(SELECTION_FITS, made_by="m25_selection")


def rt_centers(snaps, gids):
    """RT-grid centres (code units): Stage-1 selection h5, else caesar (identical values)."""
    selh5 = os.path.join(sed_output_dir, RUNS["dust_on"]["run_tag"],
                         "target_selection", selection_file + ".h5")
    if not os.path.exists(selh5):
        print(f"[fallback] {selh5} missing -> reading centres from the caesar catalogs")
    cen = grid_centres(selh5, snaps, gids, sim=sim)
    print(f"grid centres for {len(cen)} galaxies")
    return cen


def cutout_file(snap, gid):
    """Path of one Stage-0 per-galaxy particle cutout."""
    return cutouts.cutout_path(hydro_dir_base, PARTICLE_PREFIX, snap, gid)


def read_cutout(snap, gid, center_code, ptype, fields=()):
    """One Stage-0 cutout particle type -> dict(pos [proper kpc about center_code], a, h, <fields> raw);
    None if the centre, the cutout file or the particle type is missing (particles.cutouts.read_cutout)."""
    return cutouts.read_cutout(cutout_file(snap, gid), center_code, ptype, fields)


def dusty_flags(snaps, gids):
    """Part 7a global A_V aligned to (snaps, gids) -> (A_V array, dusty flag array).

    dusty: 1 (A_V > AV_DUSTY), 0 (transparent), -1 (not measured yet — run Part 7a (Q6), then re-run the caller).
    This is Part 7a's ONE-SIGHTLINE global A_V (fiducial aperture) — a coarse per-galaxy label for splitting
    figures; Part 7f builds its own A_V per (aperture, sightline).
    """
    avf = str(products.path("attenuation_vs_ism", sim=SIM_NAME))
    db = {}
    if os.path.exists(avf):
        at = Table.read(avf)
        db = {(int(s), int(g)): float(a)
              for s, g, a in zip(at["snap"], at["gal_id"], at["A_V"])}
    else:
        print(f"[dusty split] {os.path.basename(avf)} not found — run Part 7a first")
    av = align_to_rows(db, snaps, gids)
    return av, dusty_from_av(av, AV_DUSTY)


def make_seds():
    """The MakeSED handles of the three RT arms (Part 5's constructor cell; cheap, no file written)."""
    from simbanator.rt.makesed import MakeSED
    out = {key: MakeSED(sim, nnodes=1, model_run_name=cfg['run_tag'],
                        hydro_dir_base=hydro_dir_base, selection_file=selection_file,
                        output_dir=sed_output_dir, run_tag=cfg['run_tag'])
           for key, cfg in RUNS.items()}
    for key, ms in out.items():
        print(f"{key:9s} -> run_tag='{ms.run_tag}', master='{RUNS[key]['paramf']}'")
    return out


print(f"sim={sim.name}  data_dir={sim.data_dir}")
print(f"prefix={PARTICLE_PREFIX}  anchors {ANCHOR_SNAPS}")
print("aperture ladder [kpc]:", np.round(APERTURE_RADII_KPC, 2))
print("regions:", {r: f"{d['r_in']:.3g}-{d['r_out']:.3g} kpc" for r, d in REGION_DEFS.items()})
print("sightlines:", INCL_LABELS, "  region cutout:", R_CUTOUT_KPC, "pkpc")
print("SED output:", sed_output_dir)
