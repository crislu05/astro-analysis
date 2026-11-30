# Progression log

## 2026-11-16

- Split monolithic `mask.py` into `pipeline/mask/` modules: `config`, `sky`, `geometry`, `layers`, `border`, `saturated`, `bleed`, `halo`, `streak`, `state`, `pipeline`, `io`.
- Dropped validation, plotting, and source-detection code from the mask entrypoint; `mask.py` is now a thin CLI over `build_mask_state`.
- Fixed `halo_radius` missing `sigma` argument after refactor.
- Added `scipy` and `scikit-image` to `requirements.txt`; fixed CLI `summary.json` numpy int serialization.
- Added `pipeline/mask/plots.py`; CLI writes `mask_overlay.png`, `mask_layers.png`, `mask_zooms.png`, and `good_pixel_histogram.png`.
- Added `.gitignore` with `result/` (outputs only).
- Fixed `pixel_grid` to return `(xx, yy)` so halo, streak, and circle masks align with image coordinates.

## 2026-11-16 (data layout)

- FITS data moved to `astro/data/` (sibling of `astro-analysis`); removed `data/` from `.gitignore`.
- Added `paths.py` with `DATA_DIR`, `DEFAULT_MOSAIC`, and `RESULT_DIR`.
- Documented layout in `README.md`.

## 2026-11-16 (mask CLI)

- Restored entrypoints: `mask.py` and `python -m pipeline.mask` (`pipeline/mask/cli.py`).

## 2026-11-16 (no streak layer)

- Removed streak detection/masking (`streak.py`), `streak` layer, and scikit-image dependency.

## 2026-11-16 (mask plots)

- Added `paths.MASK_PLOT_DIR` (`result/mask`); `save_inspection_plots` defaults there when `outdir` is omitted.

## 2026-11-16 (detect pipeline)

- Organized detect code under `pipeline/detect/`: `config`, `background`, `segment`, `catalogue`, `synthetic`, `pipeline`, `psf`, `validation`, `plots`, `cli`.
- Added `detect.py` / `python -m pipeline.detect`; outputs default to `result/detect/` (`paths.DETECT_RESULT_DIR`).
- Moved synthetic tests to `tests/test_detect_synthetic.py`; added `pytest` to requirements.
- Removed duplicate root copies (`run_detect.py`, `*(2).py`, etc.).

## 2026-11-16 (photometry pipeline)

- Split `photometry.py` into `pipeline/photometry/`: `config`, `inputs`, `aperture`, `calibration`, `correlation`, `cog`, `synthetic`, `injection`, `plots`, `io`, `pipeline`, `selftest`, `cli`.
- Root `photometry.py` is a thin wrapper; outputs default to `result/photometry/`.
- Added `tests/test_photometry_selftest.py`.

## 2026-11-24 (Metcalfe cosmology)

- Refactored `metcalfe/cosmology/cosmology.py` into `config`, `core`, `reference`, `validate`, `summary`, `plots`, `cli`.
- Entrypoints: `metcalfe_cosmology.py`, `python -m metcalfe.cosmology`; figure under `result/metcalfe/`.
- Added `tests/test_metcalfe_cosmology.py`.

## 2026-11-24 (Metcalfe luminosity)

- Refactored `metcalfe/luminosity/luminosity.py` into `gamma`, `schechter`, `presets`, `fit`, `counts`, `validate`, `summary`, `cli`.
- Entrypoints: `metcalfe_luminosity.py`, `python -m metcalfe.luminosity`; uses `metcalfe.cosmology` for convergence checks.
- Added `tests/test_metcalfe_luminosity.py`.

## 2026-11-24 (multi-band extraction)

- Refactored `pipeline/bands/bands.py` into `config`, `io`, `resample`, `registration`, `headers`, `pipeline`, `cli`.
- Paths: SWIRE tiles beside `mosaic_r.fits` (`paths.mosaic_data_dir`); outputs `mosaic_{band}.fits` there too.
- Lab r-band FITS: prefer `mosaic_r.fits` over legacy `mosaic.fits` (`paths.LAB_MOSAIC_FILENAMES`).
- Bands extract: lab file is r; WCS fit uses archive colour tiles when `*_r_*` tiles are absent (`pipeline/bands/pipeline.py`).
- Policy: no FITS in repo (`paths.fits_product_path`, `paths.mosaic_product_dir`); `result/` keeps JSON/ECSV/PNG.
- Per-band results: `paths.pipeline_result_dir(stage, mosaic)` → `result/<stage>/r|i|U|g/`.
- Bands/mask fixes: calibration via `swire_band_calibration.json` (no silent r copy); adaptive sky fit; NaN no-data; tile sky match; SATURATE percentiles; shift degree 0.
- Root entrypoint `bands.py`; downstream CLIs take any band mosaic as the `mosaic` argument.

## 2026-11-24 (Metcalfe stellar population)

- Refactored Component C into `metcalfe/stella_population/`: `ised`, `sfr`, `photometry`, `validate`, `data_paths`, `cli`.
- Added `metcalfe/stella_population/component_c/` (C2–C6: `tau`, `ke_grid`, `run`, `selftest`); entry `metcalfe_component_c_fit.py`.
- Refactored `metcalfe/figures/` (plots only, no LaTeX); entry `metcalfe_bc95_figures.py`.
- Shared `metcalfe/stella_population/report.py` for PASS/FAIL reporting.
- Entrypoints: `metcalfe_stella_population.py` (BC95 validation); `metcalfe_component_c_fit.py` (tau/K+E); BC95 in `data/bc95/`.
- Added `tests/test_metcalfe_stella_population.py` (skipped until data present).
- Moved BC95 `.ised`, `FILTERBIN.RES`, and readme PDF to `data/bc95/`.
- Read `FILTERBIN.RES` with csp.f FILTER0 layout (`nf`, `np(100)`, `r(250,100,2)`).
- Added sections 8–9 validation: B–V/V–K vs `.1color`, τ from photographic b–r, K+E grid (53 checks pass).

## 2026-11-17 (calibration CLI)

- Added `paths.default_mosaic_path()` (prefers `mosaic_r.fits`, falls back to `mosaic.fits`), `DEFAULT_SDSS_STARS`, `CALIBRATE_RESULT_DIR`.
- Mask/detect/photometry CLIs use `default_mosaic_path()` when mosaic argument is omitted.
- Initial `claude_iter/Calibrate.py` wiring (later moved to `pipeline/calibrate/`).
- Restored positional `out_dir` (7th argument) on `calibrate.py`; `-o` overrides it.
- `paths.default_sdss_stars_path()` picks `data/Skyserver*.csv` under the repo or sibling `../data/`.

## 2026-11-17 (calibrate package)

- Moved B2 calibration from `claude_iter/Calibrate.py` into `pipeline/calibrate/` (`config`, `zeropoint`, `injection`, `zones`, `stats`, `plots`, `pipeline`, `cli`).
- Root `calibrate.py` and `python -m pipeline.calibrate` mirror mask/detect/photometry entrypoints; removed `claude_iter/`.

## 2026-11-17 (.gitignore)

- Ignore `.venv/`, `data/`, `*.fits`, `out_full/`, Python caches, and common OS/IDE junk (keep `result/` ignored).

## 2026-11-17 (classifier package)

- Moved `star_galaxy.py` into `pipeline/classifier/` (`config`, `measure`, `locus`, `classify`, `star_counts`, `plots`, `pipeline`, `cli`).
- Added `paths.CLASSIFIER_RESULT_DIR`, root `classifier.py`, and `python -m pipeline.classifier`.

## 2026-11-17 (number counts package)

- Refactored `number_counts.py` into `pipeline/counts/` (`config`, `zones`, `completeness`, `fitting`, `plots`, `pipeline`, `cli`).
- `paths.NUMBER_COUNTS_RESULT_DIR`; root `number_counts.py` and `python -m pipeline.counts` entrypoints.
- Reuses `pipeline.classifier.zones.zone_of` and `pipeline.calibrate.config.MATCH_RADIUS`.

## 2026-11-26 (bands calibration placeholder)

- Added `../data/swire_band_calibration.json` with lab r `MAGZPT`/`GAIN`/`EXPTIME` for i, u, g so extraction can write colour mosaics pending real per-band cal.

## 2026-11-26 (SDSS stars for band audit)

- Copied SkyServer `sdss_stars.csv` to `../data/sdss_stars.csv` (`paths.default_sdss_stars_path()`); re-ran `python -m debug.band_audit` on r,i,u,g.

## 2026-11-27 (BC95 3color table)

- Moved `bc95_ssp_sp_1.3color` to `data/bc95/` (Metcalfe `default_bc95_paths()`).

## 2026-11-27 (SDSS stars in repo data/)

- Moved `sdss_stars.csv` to `data/sdss_stars.csv` (tracked); mirror at `../data/sdss_stars.csv` for external FITS layout.

## 2026-11-27 (run script layout)

- Moved pipeline CLIs to `run_pipeline/` and Metcalfe entry scripts to `run_metcalfe/`; removed root stub copies.

## 2026-11-27 (detect PSF on NaN mosaics)

- Skip non-finite cutouts in `measure_stellar_fwhm` so colour-band detect validation completes.

## 2026-11-27 (repo hygiene)

- Gitignore root `sdss_stars.csv` and `bc95_ssp_sp_1.3color`; add `data/swire_band_calibration.json.example`.

## 2026-11-26 (mask NaN in halo/bleed)

- Ignore no-data NaN pixels in halo ring medians and bleed row medians so colour bands do not inflate halos to r_max.

## 2026-11-26 (band-aware calibration patch)

- Added `pipeline/bandinfo.py`, `debug/zp_check.py`; per-band sky, SDSS column, gain/ZP, star-peak SATURATE; updated calibrate/classifier/counts/bands/detect/photometry.
- `debug/band_audit.py` aligned with band-aware centroiding (no fixed `SKY_LEVEL`).

## 2026-11-28 (Metcalfe stage 1)

- Component C: tau fitted for the base models E/S0 and Sbc only; Sab, Scd and Sdm built as colour shifts and reuse their base [K+E] (`build_type_models`, `expand_to_all_types`).
- Single `PHOTON_COUNTING` setting in `stella_population/photometry.py`; dust split into `DUST_IN_COLOUR_FIT` and `DUST_IN_KE_GRID`.
- Formation redshifts set to the computed roots (6.46, 8.19, 6.76, 4.60) and tested with an independent astropy root.
- Bands: 0.2 px colour-registration flag (`COLOUR_REGISTRATION_PX`), 1 px hard limit kept.
- Added `metcalfe/DEVIATIONS.md` (Salpeter for E/S0, BC95 for BC93, filters 6/7 confirmed, measured tau and residuals).

## 2026-11-28 (Metcalfe stage 2)

- Added `metcalfe/passbands/` (SWIRE KPNO Mosaic responses, SVO checks, AB offsets, rest-frame colours, [K+E] grids in any band) and `metcalfe/counts/` (evolving count integral in any band, validation, tables, figures); entry `run_metcalfe/metcalfe_counts.py`, test `tests/test_metcalfe_counts.py`.
- Filter curves in `data/filters/`; header FILTER values confirmed with new `debug/read_headers.py`.
- Moved `expand_to_all_types` to `component_c/ke_grid.py`.

## 2026-11-30 (Metcalfe reproduction fixes)

- The paper's b and r are its ccd bands (b_ccd = B - 0.012(B - R), r_ccd = Cousins R), not photographic b_J, r_F: luminosity functions, tau fit and colours now use BC95 Buser B3 and Cousins R with the colour term. Legacy tau: E/S0 2.50 (paper 2.5), Sbc 10.05 (paper 9).
- Rest-frame colours reproduce Table 13 (u-b, b-r, r-i)_ccd exactly (smooth correction with knots at U, B, R, I); replaces the single tilt.
- No-evolution models use phi* x 1.1 (Table 13 caption). Madau (1995) intergalactic absorption added (`stella_population/igm.py`, on by default).
- Paper model curves extracted exactly from the arXiv PostScript (`metcalfe/paper_curves/`, `data/metcalfe2001/`); validation P8 reproduces the no-evolution curves to 0.04 dex (B, R, I to m = 22; U to m = 20). Evolving curves still differ by the Salpeter IMF deviation.

## 2026-11-30 (Metcalfe stages 4 and 5)

- Stage 4 (`pipeline/counts/errors.py`, counts stage): Galactic extinction (mag_0 = mag - A_X), zero-point error and cosmic variance added to every band's counts; error components (Poisson, stars, completeness) stored separately; WHDF counts of Metcalfe et al. (2001) in all four bands in `pipeline/counts/config.py`. Tests: `tests/test_counts_stage4.py`.
- Stage 5 (`metcalfe/comparison/`, `run_metcalfe/metcalfe_compare.py`): four model versions (L0, LE, P0, PE; Salpeter IMF) against the SWIRE counts in U, g', r', i' with chi^2 per band, and the WHDF counts transformed to the SWIRE bands.

## 2026-11-30 (Metcalfe audit against the paper)

- Audit (`debug/metcalfe_paper_audit.py`) found two reconstruction errors: the paper uses fixed tau (2.5, 9 Gyr) rather than fitting, and its no-evolution models carry no internal dust. Fixed: `PAPER_TAU_GYR` for the legacy model, `DUST_IN_NO_EVOLUTION = False` (K of dust-free spectra, `KEGrid.k_no_evolution`). The no-evolution curves now match the paper to 0.01 dex (U, B, R) and 0.02 dex (I) at all magnitudes; validation P8 tests all bands to m = 26 at 0.03 dex.
- Stage 3, test 3.5 (`metcalfe/sensitivity/`, `run_metcalfe/metcalfe_sensitivity.py`): sensitivity of L0, LE, P0, PE in u, g', r', i' to t_gal, z_f (formation cut), the IMF (approximate x = 3 for E/S0 and Sab), spiral dust A_B, tau and the Madau absorption, one at a time, with the data / base model offset from Stage 5 for scale. Outputs result/metcalfe/sensitivity.{json,md,png}. Result: no single change moves the non-evolving counts by more than 0.05 dex at m = 24 (data excess 0.3 to 0.56 dex); in the evolving models only the IMF (-0.4 to -0.56 dex), and partly a late formation (t_gal = 14 Gyr or z_f = 3, up to -0.27 dex in i'), act on the scale of the overshoot.
