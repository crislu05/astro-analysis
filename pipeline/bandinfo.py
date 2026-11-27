"""Band-aware helpers shared by calibrate, classifier and counts.

The lab r mosaic is in raw ADU with a sky of ~3418; the SWIRE colour mosaics
(i, u, g) are sky-subtracted and on a different flux scale. Anything that used
to be a fixed r-band number (sky level, peak threshold, SDSS column, gain)
goes through here instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SDSS_BANDS = ("u", "g", "r", "i", "z")

# Faintest SDSS PSF magnitude trusted as a complete star reference, per band.
# r keeps the lab value (21.5); i is shallower in SDSS.
SDSS_STAR_LIMIT = {"u": 21.5, "g": 21.5, "r": 21.5, "i": 21.0, "z": 20.0}

# Placeholder zero point for detect/photometry when the header has none.
# Only sets an instrumental magnitude scale; calibrate.py fits the real ZP.
NOMINAL_ZP = 25.0


def band_of(header, mosaic: Path | None = None) -> str:
    """Lower-case band name from the BAND key, the FILTER key, or the file name."""
    band = header.get("BAND")
    if band:
        return str(band).strip().lower()
    if mosaic is not None:
        from paths import band_from_mosaic_path

        return band_from_mosaic_path(Path(mosaic)).lower()
    filt = str(header.get("FILTER", "r")).strip()
    return filt[:1].lower() if filt else "r"


def sdss_mag_column(band: str) -> str:
    band = band.lower()
    if band not in SDSS_BANDS:
        raise ValueError(f"no SDSS PSF magnitude column for band '{band}'")
    return f"psfMag_{band}"


def sdss_star_limit(band: str) -> float:
    return SDSS_STAR_LIMIT.get(band.lower(), 21.5)


def effective_gain(header) -> float:
    """Header GAIN if present, else inf (no source Poisson term).

    For the resampled SWIRE mosaics the gain is unknown. Faint galaxies are
    sky-noise limited, so dropping the source Poisson term barely changes their
    errors or the injection completeness; it only underestimates errors of
    bright sources.
    """
    gain = header.get("GAIN")
    return float(gain) if gain is not None else float("inf")


def instrumental_zero_point(header) -> tuple[float, float, bool]:
    """(zp, zp_err, from_header). Falls back to NOMINAL_ZP when MAGZPT is absent."""
    if "MAGZPT" in header:
        return float(header["MAGZPT"]), float(header.get("MAGZRR", 0.0)), True
    return NOMINAL_ZP, 0.0, False


def image_sky(data: np.ndarray, mask: np.ndarray | None = None, max_pixels: int = 2_000_000):
    """Global sky level and pixel noise from unmasked finite pixels."""
    from pipeline.mask.sky import fit_sky

    good = np.isfinite(data)
    if mask is not None:
        good &= ~np.asarray(mask, bool)
    values = data[good]
    step = max(1, values.size // max_pixels)
    return fit_sky(values[::step])