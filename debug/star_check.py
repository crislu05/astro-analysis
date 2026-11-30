"""Why are bright SDSS stars not centroided in a band? (light: no detection run)

Run from the repo root:

    python -m debug.star_check u          # brightest 25 SDSS stars in u
    python -m debug.star_check u 40       # brightest 40

For each star: pixel position, whether it is on the image, NaN pixels in the
21x21 centroid cutout, the cutout peak above sky (in pixel sigmas), whether the
saved detect mask covers it, and what calibrate's centroid step would do with it.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.wcs import WCS

from paths import band_mosaic_path, default_mask_path, default_mosaic_path, default_sdss_stars_path, load_saved_mask
from pipeline.bandinfo import image_sky, sdss_mag_column
from pipeline.calibrate import config
from pipeline.mask.io import load_mosaic

warnings.filterwarnings("ignore")


def main() -> None:
    band = sys.argv[1] if len(sys.argv) > 1 else "u"
    n_show = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    mosaic = default_mosaic_path() if band == "r" else band_mosaic_path(band)
    data, header = load_mosaic(mosaic)
    ny, nx = data.shape
    mask = load_saved_mask(default_mask_path(mosaic=mosaic), data.shape)
    if mask is None:
        mask = np.zeros(data.shape, bool)
        print("no saved mask: mask column will be empty")
    sky, sigma = image_sky(data, mask)
    finite = data[np.isfinite(data)]
    print(f"{mosaic.name}: {nx} x {ny}, sky {sky:.3f}, pixel sigma {sigma:.3f}, SATURATE {header.get('SATURATE')}")
    print(f"pixel values: 99.9% {np.percentile(finite, 99.9):.1f}, max {finite.max():.1f}, NaN pixels {np.isnan(data).sum()}")

    min_peak = config.for_band("CENTROID_MIN_PEAK_SIGMA", band)
    sdss = Table.read(default_sdss_stars_path(), format="ascii.csv", comment="#")
    col = sdss_mag_column(band)
    mags = np.asarray(sdss[col], float)
    x0, y0 = WCS(header).all_world2pix(np.asarray(sdss["ra"], float), np.asarray(sdss["dec"], float), 0)
    order = np.argsort(mags)
    print(f"\n{col} range of the SDSS list: {np.nanmin(mags):.2f} to {np.nanmax(mags):.2f}; "
          f"{np.sum(mags < 20)} stars brighter than 20")
    print(f"centroid needs: 21x21 cutout on the image, no NaN, peak >= {min_peak} sigma\n")
    print(f"{col:>8} {'x':>7} {'y':>7}  {'on img':>6} {'NaN px':>6} {'peak/sig':>8} {'masked':>6}  verdict")
    reasons = {}
    for i in order[:n_show]:
        a, b = int(round(x0[i])), int(round(y0[i]))
        on = 10 <= a < nx - 10 and 10 <= b < ny - 10
        if on:
            cut = data[b - 10 : b + 11, a - 10 : a + 11] - sky
            n_nan = int(np.isnan(cut).sum())
            peak = float(np.nanmax(cut)) / sigma if np.isfinite(cut).any() else np.nan
            masked = bool(mask[b, a])
        else:
            n_nan, peak, masked = -1, np.nan, False
        if not on:
            verdict = "off the image"
        elif n_nan:
            verdict = "NaN in cutout (no data / blanked core)"
        elif not peak >= min_peak:
            verdict = "too faint for the peak cut"
        else:
            verdict = "would be centroided"
        reasons[verdict] = reasons.get(verdict, 0) + 1
        print(f"{mags[i]:8.2f} {x0[i]:7.1f} {y0[i]:7.1f}  {str(on):>6} {n_nan:6d} {peak:8.1f} {str(masked):>6}  {verdict}")
    print("\nsummary:", reasons)


if __name__ == "__main__":
    main()
