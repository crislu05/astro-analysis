"""Per-band calibration from archive headers or ``swire_band_calibration.json``."""

from __future__ import annotations

import json
from pathlib import Path

from paths import DATA_DIR

CALIBRATION_KEYS = ("MAGZPT", "MAGZRR", "EXPTIME", "GAIN", "SATURATE", "BUNIT", "FILTER")

# Common alternate keyword names on archive / reduced FITS
_HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "MAGZPT": ("MAGZPT", "ZP", "MAGZERO", "MAG_ZP", "PHOTZP"),
    "MAGZRR": ("MAGZRR", "ZPERR", "MAGZERR", "ZPRMS"),
    "EXPTIME": ("EXPTIME", "EXPOSURE", "TEXPOSUR"),
    "GAIN": ("GAIN", "CCDGAIN", "EGAIN"),
    "SATURATE": ("SATURATE", "SATLEVEL", "SATURATION"),
    "BUNIT": ("BUNIT",),
    "FILTER": ("FILTER", "FILT", "BAND"),
}


def _header_value(header, key: str):
    for name in _HEADER_ALIASES.get(key, (key,)):
        if name in header:
            return header[name]
    return None


def read_header_calibration(header) -> dict:
    return {key: _header_value(header, key) for key in CALIBRATION_KEYS if _header_value(header, key) is not None}


def calibration_json_path() -> Path:
    return DATA_DIR / "swire_band_calibration.json"


def load_json_calibration() -> dict[str, dict]:
    path = calibration_json_path()
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def merged_calibration(header, band: str) -> dict:
    """Archive header plus JSON overlay (no lab fallback)."""
    band_key = band.lower()
    cal = read_header_calibration(header)
    cal.update(load_json_calibration().get(band_key, {}))
    return cal


def header_magzpt(header, band: str) -> float | None:
    cal = merged_calibration(header, band)
    zp = cal.get("MAGZPT")
    return float(zp) if zp is not None else None


def resolve_band_calibration(
    band: str,
    archive_header,
    *,
    allow_lab_fallback: bool = False,
    lab_header=None,
) -> dict[str, float | str]:
    """Merge archive FITS keys with optional ``../data/swire_band_calibration.json``."""
    band_key = band.lower()
    cal = read_header_calibration(archive_header)
    overlay = load_json_calibration().get(band_key, {})
    cal.update(overlay)

    missing = [key for key in ("MAGZPT", "GAIN", "EXPTIME") if key not in cal]
    if missing and allow_lab_fallback and lab_header is not None:
        for key in missing:
            if key in lab_header:
                cal[key] = lab_header[key]
        missing = [key for key in ("MAGZPT", "GAIN", "EXPTIME") if key not in cal]

    if missing:
        # Not fatal: the zero point comes from SDSS stars in calibrate.py, a missing
        # GAIN means no source Poisson term, and EXPTIME is metadata only.
        print(
            f"  {band}: {missing} not in archive header or {calibration_json_path().name}; "
            "left out of the band header (calibrate.py fits the zero point from SDSS stars)"
        )
    return cal