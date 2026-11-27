"""Load FITS and persist mask products."""

from pathlib import Path

import numpy as np
from astropy.io import fits

from paths import band_coverage_path, band_from_mosaic_path
from pipeline.mask.pipeline import build_mask_state
from pipeline.mask.state import MaskState


def load_mosaic(path: str | Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path) as hdul:
        hdu = hdul[0]
        data = hdu.data.astype(float)
        header = hdu.header
    cov_path = band_coverage_path(band_from_mosaic_path(Path(path)))
    if cov_path.is_file():
        with fits.open(cov_path) as hdul:
            cov = hdul[0].data.astype(bool)
        if cov.shape == data.shape:
            data = data.copy()
            data[~cov] = np.nan
    return data, header


def run_mosaic_mask(path: str | Path) -> tuple[np.ndarray, MaskState]:
    data, header = load_mosaic(path)
    state = build_mask_state(data, header)
    return state.mask, state