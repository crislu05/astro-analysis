# Pipeline entry scripts

Run from the **repository root** (`sys.path` is adjusted inside each script).

| Script | Module alternative |
|--------|-------------------|
| `run_pipeline/mask.py` | `python -m pipeline.mask` |
| `run_pipeline/detect.py` | `python -m pipeline.detect` |
| `run_pipeline/photometry.py` | `python -m pipeline.photometry` |
| `run_pipeline/calibrate.py` | `python -m pipeline.calibrate` |
| `run_pipeline/classifier.py` | `python -m pipeline.classifier` |
| `run_pipeline/number_counts.py` | `python -m pipeline.counts` |
| `run_pipeline/bands.py` | `python -m pipeline.bands` |
| `run_pipeline/run_all.py` | parallel detect→counts over `../data/mosaic_*.fits` |

All pipeline CLIs live here only (no copies at the repo root).