# OMEGA feasibility: SIMBA measured the way OMEGA measures (Synthesizer nebular lines)

`FEASIBILITY.md` compares SIMBA's *true* SFR10 and gas-phase number ratios with OMEGA's Hα SFRs and direct-T_e
abundances. `lines.py` puts SIMBA on the observers' side: nebular lines of the young star particles from a Cloudy
grid, then the same measurements. Run it with `sbatch omega_feasibility/submit_lines.sh` (setup in its header); the
notebook shows it in Part 9. All the knobs are in `config.py` (the `LINE_*`, `HA_SFR_*`, `NO_METHOD_ZSPLIT` and
`OBS_CO_APPLY_ICF` blocks).

**Status (2026-11-18):** the chain was verified locally, on the grid's own nodes and on m25n512 snapshot 036 (z≈6,
703 galaxies, 87 resolved). The full cluster run (both boxes, z≈8/7/6) has not been done yet. The numbers below
marked *local* come from that test.

## Chain

1. **Particles** (`build_catalogue --stages stars`). For every galaxy with ≥ 30 stars, the star particles younger
   than 50 Myr: age, current mass, and the Metallicity columns Z, He, C, N, O. Older particles carry < 0.1 % of the
   Hα of a constant SFH. SIMBA stores no initial masses: below 50 Myr the difference is a few per cent.
2. **Lines** (Synthesizer 1.3.1, `NebularLineEmission`, per particle, fesc = 0, no dust).
   - **Grid.** `bpass-2.2.1-bin_chabrier03-0.1,300.0_cloudy-c23.01-sps-resolution0p05` (data-service release 239):
     - BPASS 2.2.1 binaries, Chabrier 0.1–300 M⊙ (SIMBA's IMF), Cloudy c23.01;
     - spherical geometry, n_H = 316 cm⁻³;
     - Jenkins+09 depletion with F\* = 0.5, Orion grains;
     - the "ref" U model: U = 0.01 at 1 Myr and Z = 0.01, scaled as Q^1/3.
   - **Metallicity.** Each particle sits on the grid at the metallicity whose Cloudy **gas-phase** O/H equals its own
     O/H.
   - **C and N lines.** These are scaled by the particle's C/O and N/O over the grid's (trace-element approximation).
     So the line C/O and N/O follow SIMBA's yields, not the grid's built-in pattern. Checked: shifting the input
     C/O and N/O by −0.3 dex shifts the recovered values by exactly −0.3 dex.
3. **Measurements** (PyNeb 1.1, summed lines of each galaxy):
   - **SFR(Hα).** Two calibrations:
     - Kennicutt & Evans 2012, log C = 41.27 (to be confirmed against OMEGA's);
     - "BPASS low Z", the same grid's constant-SFR L(Hα)/SFR at Z = 0.002 over 100 Myr: log C = **41.80**.
   - **n_e** from [SII]6731/6716.
   - **T_e(O²⁺)** from [OIII]4363/(4959+5007).
   - **T_e(O⁺)** = 0.7 T_e(O²⁺) + 0.3 (Garnett 92; the grid has no [OII]7320,30).
   - **O/H** = O⁺/H⁺ + O²⁺/H⁺.
   - **C/O** = C²⁺/O²⁺ from CIII]1907,09 / OIII]1661,66, with two choices of ICF:
     - ICF = 1;
     - ICF(log U) in the manner of Berg+19, calibrated on the grid's nodes as log[(C/O)_in / (C²⁺/O²⁺)_lines]
       vs log U. SIMBA's log U is the Hβ-weighted U of the particles. OIII]1661,66 need the 6-level O III atom
       (FFT04 + AK99 collision strengths).
   - **N/O**, two methods, chosen per OMEGA galaxy by the obs column `NO_method`:
     - optical: N⁺/O⁺ from [NII]6584 / [OII]3727;
     - UV: (N²⁺ + N³⁺)/O²⁺ from NIII]1750 + NIV]1486 over OIII]1661,66.
     A blank `NO_method` falls back to optical below z = 7.1 and UV above, since [NII] leaves G395M at z > 7.1.
4. **Truth.** The Hβ-weighted number ratios of the same particles.

## What the grid and the simulation actually contain

- **Grid depletion.** Synthesizer < 0.10 handed Cloudy the **total** abundances, despite its own comment
  ("element abundance … {abundances.total} no grains", `photoionisation/cloudy23.py` in 0.8.5b0 and 0.9.1b0).
  0.10.0 and 1.x hand it the **depleted** ones. The two builds of this grid on the data service:

  | release | built with | Cloudy saw | T_e O/H − input on the 1 Myr nodes ("gas" match) |
  |---|---|---|---|
  | 168 (no `-resolution0p05`) | 0.8.5b1.dev124 | total | +0.07 to +0.14 dex (= the 0.13 dex O depletion) |
  | **239** (`-resolution0p05`, used) | 1.0.2.dev419 | depleted | **−0.01 to −0.07 dex** |

  `LINE_GRID_OH = "gas"` is therefore right for release 239. `lines.py` warns when the grid's build version and the
  knob disagree. The newest data-service build of the plain grid (release 2, `_updated-star-fraction`) is from
  Synthesizer 0.9.7b1, i.e. still the total-abundance era.
- **SIMBA's Metallicity is gas-phase.** Dust is a separate field (`Dust_Masses` × `Dust_Metallicity`, the latter
  normalised to the dust mass). In m25n512 at z≈0.4, 28–37 % of star-forming gas particles hold more C, O, Mg or Si
  in dust than in `Metallicity`. That would be impossible if `Metallicity` included the dust. At z≈6 it hardly
  matters: median D/Z is 2.6 % and the dust holds 1.5 % of the O (< 0.01 dex). Star particles carry no dust and
  inherit the gas-phase metals at birth. The "true" O/H is gas-phase in both the line chain and `FEASIBILITY.md`.
- **NIII]1750.** The grid line `N 3 1749.67A` is that single component of the multiplet. Treated as the single line,
  the UV N/O recovers the input to within −0.02 to −0.05 dex on the nodes; treated as the whole blend, it misses by
  −0.3 to −0.4 dex.
- **The grid's U is nearly fixed.** On the nodes (≤ 10 Myr, 10⁻⁴ ≤ Z ≤ 0.014), log U spans only −2.63 to −1.96, so
  SIMBA galaxies sit at a Hβ-weighted log U ≈ −2.2. OMEGA's log U spans −2.5 to −1.0. This, not SIMBA, sets SIMBA's low O32: log
  O32 0.2–0.75 (resolved analogues) against OMEGA's 0.9–1.9 (*local*). The grid ICF(log U) is applied with log U clipped to that
  calibration range, so it is never extrapolated to OMEGA's U.

## The chain on the grid's own nodes (single age, single Z; release 239)

| quantity | line − input: min / median / max |
|---|---|
| 12+log(O/H)_Te (vs gas) | −0.17 / −0.04 / −0.00 (most negative at Z = 10⁻⁴ and 10 Myr) |
| log C/O, ICF = 1 | −0.22 / −0.07 / +0.23 |
| log C/O, ICF(log U) | −0.15 / −0.02 / +0.30 |
| log N/O, optical | −0.14 / −0.06 / +0.05 |
| log N/O, UV | −0.05 / −0.04 / +0.14 |

The ICF(log U) fit cannot remove the metallicity dependence at fixed U: C/O stays −0.13 dex low at Z = 10⁻⁴. The
full table is written to `output/omega_feasibility/omega_lines_gridtest.csv` on every run.

## The T_e method on a mixture of metallicities (scientifically useful)

A galaxy is a luminosity-weighted mixture of HII regions. [OIII]4363 is dominated by the hottest, i.e. the most
metal-poor, emitters, so the single T_e of the summed spectrum is too high and the O/H too low. In m25n512 at z≈6
(*local*, release 239, 87 resolved galaxies):

- O/H(T_e) − true (Hβ-weighted) = **−0.13 dex** median (16–84 %: −0.26 to −0.07), against a −0.045 dex median on
  single nodes. Mixing alone adds about −0.1 dex.
- The offset grows with the Hβ-weighted spread σ of the emitting particles' 12+log(O/H): ≈ −0.08 at σ = 0.2 and
  ≈ −0.23 at σ = 0.55 dex (fourth panel of `omega_f_line_bias`).
- This goes in the same direction as temperature fluctuations (t²), and it makes direct-T_e abundances of
  integrated spectra biased low even without t². Part of SIMBA's 0.2–0.3 dex metal-richness relative to OMEGA
  (`FEASIBILITY.md` §5.3) is this measurement effect.
- An aside on the old grid (release 168): its +0.13 dex node bias happened to cancel the mixing bias, which is why
  the first test gave ≈ 0.

## First comparison with OMEGA (*local*, z≈6 snapshot only, m25n512)

- **SFR.** SFR(Hα)_KE12 − SFR10 = **+0.43 dex** (16–84 %: +0.27 to +0.54); SFR(Hα)_BPASS − SFR10 = −0.10 dex. The
  M\*–SFR offset to OMEGA (+0.57 dex in true SFR10) therefore depends almost entirely on which calibration OMEGA
  used. With KE12, the OMEGA points sit inside the SIMBA locus.
- **Abundances.** O/H(T_e) on SIMBA moves down by ~0.13 dex (mixing), towards OMEGA's low-O/H galaxies.
- **C/O and N/O.** Line C/O − true: −0.07 (ICF = 1) and −0.02 dex (ICF(log U)); N/O optical +0.005, UV +0.06
  (16–84 %: −0.13 to +0.28; the UV lines are faint and noisier).
- **Limits.** OMEGA's N/O upper limits and O32 lower limits are drawn as arrows. In the overlap statistic they are
  censored: a limit counts as inside when some value on the allowed side is inside the 95 % locus. Limits never
  enter the offsets. `lines_tables.md` reports `n_limits` and `n_inside_detections` separately.

## Open

- OMEGA's Hα calibration constant (`HA_SFR_LOGC`).
- The per-galaxy `NO_method` column of `omega_obs_z6-8.csv`, to be filled in by hand (blank → the redshift rule).
- Whether OMEGA's logCO already includes an ICF. If it is C²⁺/O²⁺ only, set `OBS_CO_APPLY_ICF = True` to apply the
  same ICF(log U) at OMEGA's log U.
- Published Berg+19 coefficients can replace the grid-calibrated ICF (`LINE_ICF_C_COEFFS`, `LINE_ICF_C_URANGE`).
- The narrow U range of the "ref" grid. A grid with U as an axis exists (release 240,
  `…_varied_ionisation_parameter_hydrogen_density_planeparallel`, 8.1 GB, plane-parallel) if the O32 gap needs
  closing. It would need a per-particle U prescription.

## The spectra (`spectra.py`, steps 4–6 of `submit_lines.sh`)

The line stage gives line luminosities only. `spectra.py` builds the whole intrinsic spectrum of each galaxy and
measures it the way a NIRSpec observer would. Run it with `STEPS="4 5 6" sbatch omega_feasibility/submit_lines.sh`;
the notebook shows it in Part 10. The knobs are the `SPEC_*` block of `config.py`.

**Chain.**
1. **Particles** (`build_catalogue --stages allstars`): every star particle of the same galaxies, any age. The
   continuum needs the old stars; the lines do not.
2. **Spectrum** (Synthesizer 1.3.1, integrated per galaxy, fesc = 0, no dust, rest frame 800–8000 Å):
   - stellar continuum = the grid's `transmitted` spectrum, nebular continuum = `nebular_continuum`, all stars;
   - lines = all 163 grid lines in the range, from the particles younger than `LINE_AGE_MAX_MYR`, with the C and N
     lines rescaled to the particle's C/O and N/O. This is the same computation as the line stage. Checked: Hα agrees
     with `omega_lines.csv` to 10⁻¹⁴ dex.
   - The lines are stored apart from the continuum. When a spectrum is drawn, each line becomes a Gaussian of width
     `SPEC_SIGMA_KMS` (50 km/s) combined with the resolution R (`SPEC_R` = 1000, the NIRSpec medium gratings).
   - The IGM is taken as opaque at z > 6: no flux blueward of Lyα and no Lyα line in the drawn spectra (no damping
     wing).
   - Arrays are stored for the resolved star-forming centrals and every forward-matched analogue (`SPEC_STORE`).
     Measurements are made for every galaxy with ≥ 30 stars.
3. **Measurements** (intrinsic):
   - M_UV: the mean L_ν over 1450–1550 Å.
   - β: a power-law fit over the Calzetti+94 windows.
   - EW₀ of Hα, Hβ, [OIII]5007, [OIII]+Hβ, [OIII]4363, [OII]3727, CIII]1907,09 and HeII1640, each against the median
     continuum within ±50 Å of the line.
   - ξ_ion = L(Hα)/1.36×10⁻¹² erg over L_ν(1500).
   - The Balmer jump: ⟨f_ν⟩ over 3500–3640 Å against ⟨f_ν⟩ over 3700–3800 Å, on the continuum.
   - The nebular share of the continuum at 1500 and 5000 Å.
   - **Blending**: the flux from other lines inside ±1 FWHM of [OIII]4363 and of [NII]6584, relative to the line's own
     flux, at `SPEC_R_BLEND` = R 100 (PRISM) and 1000.
4. **Comparison with OMEGA**:
   - OMEGA's MUV is dust-corrected with Calzetti, A₁₅₀₀ = 2.55 × `SPEC_CONT_AV_FACTOR` × AV, and compared with SIMBA's
     intrinsic M_UV.
   - Figure h places the K matched analogues of each OMEGA galaxy at its redshift, in the observed frame, with its AV.

**Caveats.**
- SIMBA stores no initial masses. The old stars enter at their current mass, so their continuum is low by the
  returned fraction. EWs are therefore slightly high in the galaxies with the most old light.
- The lines come from the same fixed-U grid as the line stage, so the narrow log U applies here too.

**First results** (*local*, m25n512 snapshot 036, z≈6, 87 resolved star-forming centrals; 16 / 50 / 84 %):

| quantity | 16 % | median | 84 % |
|---|---|---|---|
| M_UV (intrinsic) | −20.4 | −19.5 | −19.0 |
| β (intrinsic) | −2.42 | −2.35 | −2.29 |
| EW₀(Hα) [Å] | 370 | 560 | 810 |
| EW₀([OIII]+Hβ) [Å] | 400 | 680 | 1070 |
| EW₀([OIII]4363) [Å] | 2.4 | 4.3 | 7.3 |
| log ξ_ion [Hz erg⁻¹] | 25.28 | 25.38 | 25.47 |
| log Balmer jump | 0.00 | 0.04 | 0.08 |
| f_neb(1500 Å) | 0.09 | 0.12 | 0.14 |
| [OIII]4363 blend, R = 100 / 1000 | 6.4 / 0.001 | 7.5 / 0.001 | 10 / 0.002 |
| [NII]6584 blend, R = 100 / 1000 | 14 / 0 | 23 / 0 | 47 / 0 |

- **The EWs and ξ_ion are in the range JWST reports at z≈6**; at the median, the nebular continuum is 12 % of the UV.
  None of these galaxies is nebular-dominated: the Balmer jump is at most weakly positive.
- **Direct-Tₑ needs the gratings.** At PRISM resolution, Hγ puts 7.5× the flux of [OIII]4363 inside its window, and
  Hα puts 23× the flux of [NII]6584 inside its window.
- **M_UV vs M\***: only the two OMEGA galaxies at z≈6 can be tested locally. Both lie inside the 95 % locus; their
  offsets from the SIMBA median at fixed M\* are −1.05 and +0.26 mag (negative = brighter). The z≈7–8 galaxies need
  the cluster run.
