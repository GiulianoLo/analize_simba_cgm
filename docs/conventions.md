# Conventions

One place for the conventions every project assumes: identifiers, units, frames, members, apertures, the
event clock, AGN states, merger trees, divisions and knobs. Each item names the code that implements it.
The values a product's content depends on are also recorded in `simbanator.io.registry.CONVENTIONS`; writers
stamp them (`products.stamp`) and `products.check` compares a file against them (see `docs/products.md`).
Merged from the notebooks' convention cells (ks_tracks, powderday_flux / m25_cigale) and the restructure
decisions D1-D6 (`docs/restructure_plan.md`).

## Runs and identifiers

- **Runs** (`config/simulations.json`, a visible, hand-edited file): `cis100` = m100n1024 (100 Mpc/h), `cis50` =
  m50n512 (50 Mpc/h, fiducial), `cis50nox` / `cis50nojet` / `cis50noagn` = the 50 Mpc feedback variants, `cis25` =
  m25n512 (25 Mpc/h, 8x the mass resolution). Figures use the full run names (m100n1024 ...), not these keys.
- **Anchors**: the m25 ladder z = 0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.0 = snapshots 134, 125, 116, 110, 105,
  100, 95, 90, 83, 78 (the same snapshot <-> z mapping in every box).
- **`gal_id`** = the galaxy's index in the caesar catalogue of its anchor snapshot. Along a branch, **`cat_idx`** /
  **`gx`** is the catalogue index of the main progenitor at that snapshot (it names a cutout file).
- **Row keys**: `(box, snap, gal_id)`; `gkey = "<anchor snap>_<gal_id>"` inside one box. One galaxy reached from several
  anchors keeps one branch id (`gid`); `uniq` marks the row kept when each galaxy counts once
  (`histories.events.dedup_branches`, fingerprint of log M* at 0.8 / 1.5 / 2.5 Gyr).

## Units and cosmology

- **Radii**: caesar radii and positions are **comoving** kpc (kpccm, h-less); products store **physical** kpc (x a).
  `box * 1000` is kpc/h: do not compare it with h-less positions (the residual_dust overdensity bug, G5 finding).
- **Cosmology**: Planck15 throughout the histories, the quench finder and the formation times (SIMBA's own h = 0.68,
  Omega_m = 0.30 differ at the sub-percent level in ages). CIGALE runs: the SFH age must stay below the Planck18 age
  at round(z, 2) (CIGALE 2025.1 masks every fit otherwise): use the floored Planck18 age - 1.
- **H2**: SIMBA's particle H2 is hydrogen-only, split as caesar does (`h2_recipe = "caesar-v1"`,
  `particles.grains.gas_components`). Observed M_H2 (alpha_CO = 4.36) includes helium: x `HE_FACTOR` = 1.36 on the
  simulated H2 in comparisons only; tables keep raw masses.

## Frames, members, apertures

- **Frame** (`frame = "pos@evecs"`): `principal_axes` returns the axes as the COLUMNS of `evecs`; principal-frame
  coordinates are `pos @ evecs`; face-on = columns (0, 1), edge-on = (0, 2). `pos @ evecs.T` is the wrong plane (the
  old quench_mode / box_resolution helpers). For spheroids the frame is nearly degenerate: "face-on" is nominal.
- **Members**: CAESAR's `glist` / `slist` (the `member` flag of the reduced files). Cutouts hold every particle within
  100 physical kpc (CGM, satellites); analyses say when they use non-members (`grains.measure_zone_budget` does).
- **Half-mass apertures**: M(<R50) / pi R50^2 is identically 0.5 M_tot / pi R50^2, the observed convention; no extra
  0.5. The observed SFR convention assumes SFR follows the CO: `logSigmaSFR_obs`; `logSigmaSFR_inside` is literal.
  Fixed apertures (1 / 3.16 / 10 kpc) never carry a 0.5 and are a different Sigma from the observed one.
- **RT apertures**: the hyperion rungs 1, 3.16, 10, 31.6, 100 kpc, 4 sightlines; regions are differences of rungs.
- **Particle floors**: Sigma needs >= 10 gas particles in the aperture, R50(H2) >= 5 H2-bearing particles, a kappa >= 10
  weighted particles; below them the value is NaN and counted, never filled.
- **Sizes**: caesar half-mass radii (R50, Sigma_e, compactness) are not observer sizes: no size axes, cuts or
  size-mass overlays in the analyses.

## Star formation and the event clock

- **SFR**: fiducial = member stars formed within 100 Myr / 100 Myr (`sfr100`); also 25 Myr and the instantaneous gas
  SFR. SFR = 0 is censored (drawn at the one-particle floor, out of the medians).
- **Quench finder** (`histories.events.find_quenching_times`): SFT = sSFR crossing below 1/t_H, QT = the following
  crossing below 0.2/t_H, sSFR staying below 1/t_H through QT + 0.2 QT; the last event of a branch counts.
  `smooth_window = 1` (a 3-snapshot boxcar erased the fast mode); `keep_zero = False` (D1: SFR = 0 snapshots are
  below resolution and dropped).
- **Critical points** (G3, product `critical_points`, `histories.events.EVENTS`): t_first, t_acc, t_ign (first
  radiative state), t_big, t_gate, t_jet (SIMBA's jet criterion first met), t_x1 (X-ray channel first on), t_sft,
  t_qt, t_anchor, tau_q = t_qt - t_sft. Every analysis reads its event times from this product, never a recipe of its
  own.

## AGN states

- SIMBA's criteria (`simbanator.agn`): jet mode = M_BH > 10^7.5 Msun (`JET_LOGMBH`) and f_Edd < 0.2 (`JET_FEDD`);
  full-speed jet at f_Edd <= 0.02; X-ray heating needs the jet at full speed and M_gas/M* < 0.2 (`XRAY_FGAS_MAX`).
- `require_accretion = True` (D2): a BH with f_Edd = 0 is dormant, jet weight 0.

## Merger trees

- Main branches follow **star-ID links** (`tree_links = "starid_skip"`: one-step links + skip links over the
  non-reciprocal steps, `histories.links`); caesar's `progen` links mislink ~6 % of satellites per step. Runs
  without particle files on the cluster (`cis50`, `cis50nox`) use caesar progen (`registry.TREE_LINKS_BY_BOX`);
  every product stamps the links it used. m25 star-ID walks stop at snapshot 19 (no particle files 10-18).
- A satellite whose branch runs back into the main branch is a fragment, not a merger
  (`histories.mergers.starid_mergers`).

## Divisions

- D4: there is no default division. An analysis is undivided unless it names a scheme. Live schemes: the quenching
  mode (fast / slow, from the critical points) and the Q4 peel (`peel_labels`: dusty / dust-poor / intermediate QGs).
- The AGN coupling classes (weak / intermediate / strong) and the X-ray-dose / extent / route divisions were tested
  and rejected: no trace in live code (a cached table that still carries an `agn_class*` column has it dropped).

## Knobs and provenance

- Every knob of a project lives in `projects/<project>/params.toml` (`[common]` + one section per notebook), read by
  `simbanator.io.params.load`; no knob values in analysis cells, no environment variables. Values were carried over
  unchanged from the cluster copies; they are tuned there.
- Products are written through `simbanator.io.products` (path from the registry, `stamp` after writing). A product
  whose known reason to be stale is listed in the registry (`stale`) keeps that flag until rebuilt with the current
  conventions (D3: no rebuilds during the restructure).
