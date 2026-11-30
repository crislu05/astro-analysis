# Local data (not tracked in git except these README files)

**No FITS files belong inside the repo.** Mosaics and tiles go in **`../data/`** (`paths.DATA_DIR`). This repo’s **`data/`** folder holds small reference files (e.g. `sdss_stars.csv`); pipeline tables and plots stay in **`result/`**. Copy `sdss_stars.csv` to `../data/` too if you only keep FITS outside the repo ( `paths` checks both locations).

| Location | Typical contents |
|----------|------------------|
| `data/mosaic_r.fits` | Lockman **r**-band lab mosaic — this *is* the r band on the reference grid (not rebuilt from tiles). Archive `*_r_*` tiles are optional. Legacy name `mosaic.fits` still works. |
| `../data/mosaic_{i,u,g,...}.fits` | Bands i, U, g cut onto the same grid (`python run_pipeline/bands.py`) |
| `../data/bands/coverage_*.fits` | Band extraction coverage maps |
| `../data/pipeline/` | Pipeline FITS mirrored from would-be repo paths (e.g. segmentation) |
| `result/bands/` | Extraction `extraction_report.json` only |
| `data/LH_Mosaic_opt_tile_*_*_mos32.fits` | SWIRE archive tiles (same folder as `mosaic_r.fits`) |
| `data/swire_band_calibration.json` | Per-band `MAGZPT`, `GAIN`, `EXPTIME` when SWIRE tiles omit them (see `swire_band_calibration.json.example`) |
| `data/sdss_stars.csv` (this folder) | SkyServer star list for calibrate/classifier (`paths` prefers here, then `../data/`) |
| `data/bc95/` | Bruzual & Charlot 1995 files for Metcalfe Component C (see `bc95/README.md`) |

Clone the repo, then copy or download datasets into the paths above before running the matching CLIs.