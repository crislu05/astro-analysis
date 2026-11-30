# Deviations from Metcalfe et al. (2001)

Stage 1 of the Metcalfe model plan. Each item is a known difference from the paper, or a value
the pipeline measures in place of the one the proposal assumed.

| Item | Paper | This implementation | Where |
|------|-------|---------------------|-------|
| SSP library | Bruzual & Charlot (1993) | BC95 files (`bc95_ssp_sp_1`), the closest release available | `stella_population/data_paths.py` |
| IMF for E/S0 and Sab | x = 3, cut at 0.5 Msun | **Salpeter** for every type (no x = 3 SSP in BC95 here). Major: present-day colours barely change, but young early types are 3 to 4 mag too bright at z = 2 to 5, giving an excess (bump) of up to 0.6 dex in the evolving counts at m ~ 21 to 25. Not corrected; see the Stage 2 report | `component_c/config.py: IMF_DEVIATION` |
| b and r bands | the paper's ccd bands: b_ccd = B - 0.012 (B - R), r_ccd = R (Cousins) | same since 2026-11-30: BC95 Buser B3 (14) and Bessell Cousins R (84), colour term applied (`Bands.colour_term`). Before: photographic b_J, r_F (filters 6, 7), which was wrong | `component_c/config.py: MODEL_B_ID, MODEL_R_ID` |
| Type models | two fixed histories: tau = 2.5 Gyr (E/S0, Sab), 9 Gyr (Sbc, Scd, Sdm); not fitted | legacy: the paper's fixed tau (since 2026-11-30; before, tau was fitted). Updated: tau refitted so a galaxy of the updated age has the Table 13 b - r (our extension). Sab, Scd, Sdm share their base model's [K+E] | `component_c/config.py: PAPER_TAU_GYR` |
| Dust | A_B = 0.3 on Sbc, Scd, Sdm, introduced for the evolution model | same in the evolving models; **none in the no-evolution models** (since 2026-11-30, inferred from the paper's curves, which are reproduced to 0.01 dex only without it) | `component_c/config.py: DUST_IN_NO_EVOLUTION` |
| Photon counting | not stated | one setting, `photometry.PHOTON_COUNTING = False` (energy-weighted), used by every photometry function | `stella_population/photometry.py` |
| Formation redshift | paper: 6.3 (q0 = 0.05), 7.9 (Lambda) | computed roots of t_lb(z_f) = t_gal: 6.46, 8.19 (updated 6.76, 4.60). The paper's 6.3 is not exactly consistent with 16 Gyr; small effect on counts | `cosmology/config.py: Z_FORMATION` |
| Intergalactic absorption | Madau (1995) in all models | same since 2026-11-30 (`IGM_ABSORPTION = True`), applied to [K+E] and K | `stella_population/igm.py` |
| No-evolution normalisation | phi* x 1.1 for no-evolution models (Table 13 caption) | same since 2026-11-30 | `counts/config.py: NO_EVOLUTION_PHI_FACTOR` |
| Band registration | (not applicable) | hard limit 1.0 px; colour target 0.2 px, flagged when exceeded | `pipeline/bands/config.py` |

## Measured values

Base-model tau, Gyr (legacy: the paper's fixed values; updated: fitted to (b - r)_ccd with BC95,
Salpeter, dust on Sbc):

| t_gal | E/S0 | Sbc |
|-------|------|-----|
| 16.0 (legacy) | 2.5 fixed (fit 2.50) | 9 fixed (fit 10.05) |
| 13.0 | 1.61 | 7.15 |
| 12.5 | 1.46 | 6.73 |

Colour shifts (b - r): Sab -0.21 from E/S0; Scd -0.32 and Sdm -0.41 from Sbc.

The fit at 16 Gyr in the paper's ccd bands recovers E/S0 exactly and Sbc 12% high; the paper
itself does not fit tau, so the fit is now a check only.

Band registration residuals (`result/bands/extraction_report.json`): i 0.40, u 0.35, g 0.39 px.
All three exceed the 0.2 px colour target and are flagged `colour_registered: false`.

## Stage 2: the model in the SWIRE bands

| Item | Choice | Where |
|------|--------|-------|
| System response | filter transmission only (SVO KPNO Mosaic curves); CCD QE and atmosphere optional, off | `passbands/config.py` |
| Vega spectrum | BC95 Kurucz file scaled to 3.44e-9 erg/s/cm2/A at 5556 A for AB offsets | `passbands/response.py` |
| Rest-frame colours | Table 13 (u-b, b-r, r-i)_ccd reproduced exactly: present-day spectrum times a smooth correction with knots at U, B, R, I (delta_B = 0); other bands (g', r', i') from the corrected spectrum; z = 0 only, [K+E] stays the base model's | `passbands/model.py` |
| Paper bands for comparison | u_ccd ~ Buser U (12), b_ccd ~ Buser B3 (14) + colour term, r_ccd = Cousins R (84), i_ccd = Cousins I (85) | `component_c/config.py: PAPER_BAND_IDS` |
| Model magnitude system | Vega (BC95, energy counting); converted to AB with m_AB - m_Vega per band | `counts/integral.py` |

AB minus Vega (ours / SVO): U +0.851 / +0.859, g' -0.087 / -0.112, r' +0.161 / +0.152, i' +0.397 / +0.395.

## Reproduction of the paper's model curves (legacy, q0 = 0.05)

Ours minus the paper's curves (exact, from its PostScript figures 10 to 13), dex:

| Band | Model | m = 18 | 20 | 22 | 24 | 26 |
|------|-------|--------|----|----|----|----|
| U | no evolution | -0.01 | +0.00 | +0.00 | +0.00 | +0.01 |
| B | no evolution | -0.01 | +0.00 | +0.00 | +0.00 | -0.00 |
| R | no evolution | -0.01 | -0.00 | +0.00 | -0.00 | -0.01 |
| I | no evolution | -0.02 | -0.02 | -0.02 | -0.02 | +0.00 |
| R | evolving (Salpeter early types) | +0.05 | +0.09 | +0.43 | +0.50 | +0.15 |

No evolution: reproduced to 0.01 dex in U, B, R and 0.02 dex in I at every magnitude (paper tau,
no dust without evolution; validation P8). Evolving: the excess is the Salpeter IMF deviation; with
an approximate x = 3 IMF it falls to -0.01 to -0.06 dex (debug/metcalfe_paper_audit.py).

## Stages 4 and 5: comparison with the SWIRE counts

| Item | Choice | Where |
|------|--------|-------|
| IMF in the compared models | Salpeter for every type (see the IMF row above): the evolving versions LE and PE overpredict the faint counts | `comparison/config.py` |
| Normalisation | the paper's phi* (h rescaled for Planck), not refitted to these data; no-evolution versions use 1.1 phi* | `counts/config.py` |
| Galactic extinction | E(B-V)_SFD = 0.007 from I_100 = 0.38 MJy/sr (Lonsdale et al. 2003) x 0.0184 (SFD 1998), SF11 coefficients; replace with the IRSA value when available | `pipeline/counts/config.py` |
| Cosmic variance | A_w(1 deg) of R-limited samples (Roche & Eales 1999) at the bin's R-equivalent magnitude; a lower bound for differential bins | `pipeline/counts/errors.py` |
| WHDF counts in SWIRE bands | shifted by the model's horizontal offset between the paper band and the SWIRE band (mean of evolving and non-evolving legacy models) | `comparison/compare.py` |
