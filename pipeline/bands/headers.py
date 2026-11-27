"""Output headers aligned with the lab mosaic for downstream pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeline.bands.calibration import resolve_band_calibration
from pipeline.bands.config import CALIBRATION_KEYS


def estimate_saturation(image, header_sat=None, min_peak_sigma=200.0, n_bins=25):
    """Saturation level from the pile-up of bright star peaks.

    Saturated stars all clip at (about) the same value, so the peaks of bright
    sources pile up in one bin of a log-spaced histogram. Returns the lower edge
    of that bin, and the number of peaks at or above it. A header SATURATE wins.

    Checked on the lab r mosaic: gives ~36,500 against the header 36,000.
    """
    from scipy import ndimage

    if header_sat is not None:
        return float(header_sat), 0
    finite = np.isfinite(image)
    if not finite.any():
        return float("nan"), 0
    sample = image[finite][:: max(1, int(finite.sum()) // 2_000_000)]
    sky = float(np.median(sample))
    sigma = float(1.4826 * np.median(np.abs(sample - sky)))
    filled = np.where(finite, image, -np.inf)
    local_max = (filled == ndimage.maximum_filter(filled, size=7)) & finite
    peaks = image[local_max & (image > sky + min_peak_sigma * sigma)] - sky
    if peaks.size < 20:
        return float(np.nanmax(image)), 0
    logp = np.log10(peaks)
    counts, edges = np.histogram(logp, bins=n_bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    upper = centres > 0.5 * (edges[0] + edges[-1])  # upper half of the log range
    k = int(np.argmax(np.where(upper, counts, -1)))
    while k > 0 and counts[k - 1] >= 0.3 * counts[k] and upper[k - 1]:
        k -= 1  # pile-up spread over neighbouring bins by resampling
    level = sky + 10 ** edges[k]
    return float(level), int(np.sum(peaks + sky >= level))


def output_header(
    lab_header,
    band_header,
    band: str,
    saturation,
    tiles_used,
    lab_path: Path,
    *,
    band_is_lab_r: bool = False,
):
    """Lab WCS layout with per-band calibration (never silent r-band copy for colour bands)."""
    header = lab_header.copy()
    for key in ["BZERO", "BSCALE", "BLANK", *CALIBRATION_KEYS]:
        header.remove(key, ignore_missing=True)

    cal = resolve_band_calibration(
        band,
        band_header,
        allow_lab_fallback=band_is_lab_r,
        lab_header=lab_header if band_is_lab_r else None,
    )
    for key, value in cal.items():
        header[key] = value

    sat_from_header = cal.get("SATURATE")
    if sat_from_header is not None:
        header["SATURATE"] = sat_from_header
    else:
        value, plateau = saturation
        header["SATURATE"] = (value, "estimated from star-peak pile-up")
        if plateau < 20:
            print(
                f"  WARNING: weak saturation pile-up ({plateau} peaks); "
                f"SATURATE = {value:.1f}, CHECK IT"
            )

    header["FILTER"] = cal.get("FILTER", band_header.get("FILTER", band))
    header["BAND"] = band.lower()
    header["REFFRAME"] = (lab_path.name, "pixel grid and WCS copied from")
    for index, tile in enumerate(tiles_used, start=1):
        header[f"SRCFILE{index}"] = tile["file"]
        header[f"ZPSCALE{index}"] = (tile["zp_scale"], "flux scale applied to this tile")
    header["HISTORY"] = "Bilinear resampling x pixel-area Jacobian onto the lab grid,"
    header["HISTORY"] = "with an empirical polynomial WCS correction measured on r band."
    return header