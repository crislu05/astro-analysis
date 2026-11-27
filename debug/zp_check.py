"""Zero-point check per band with the band-aware fixes (heavy: mask + detect per band).

Run from the repo root after applying the patch:

    python -m debug.zp_check            # r g i u
    python -m debug.zp_check u          # one band

For each band: load mosaic (no-data -> NaN from the coverage map), build the mask,
detect, run aperture photometry and fit the SDSS zero point. Prints one line per
band and writes result/debug/zp_check.json. Changes nothing else.

For colour bands it uses the star-peak SATURATE estimate and drops MAGZPT/GAIN/
EXPTIME in memory, i.e. what the patched bands.py writes, so it can run before
you re-extract the mosaics.
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
from astropy.table import Table
from photutils.segmentation import SegmentationImage, SourceCatalog

from paths import RESULT_DIR, band_mosaic_path, default_mosaic_path, default_sdss_stars_path
from pipeline.bandinfo import effective_gain
from pipeline.bands.headers import estimate_saturation
from pipeline.calibrate.zeropoint import zero_point
from pipeline.detect import detect
from pipeline.mask import build_mask_state
from pipeline.mask.io import load_mosaic
from pipeline.photometry.aperture import run_photometry
from pipeline.photometry.inputs import PhotometryInputs

warnings.filterwarnings("ignore")


def check_band(band: str, sdss: Table) -> dict:
    t0 = time.time()
    path = default_mosaic_path() if band == "r" else band_mosaic_path(band)
    data, header = load_mosaic(path)
    header = header.copy()
    if band != "r":
        header["SATURATE"] = estimate_saturation(data)[0]
        for key in ("MAGZPT", "MAGZRR", "GAIN", "EXPTIME"):
            header.remove(key, ignore_missing=True)
    header["BAND"] = band

    mask = build_mask_state(data, header).mask
    clean = np.nan_to_num(data)
    gain = effective_gain(header)
    res = detect(clean, mask, gain=gain)
    cat = res.catalogue
    segm = res.segmentation.segm.data
    inp = PhotometryInputs(clean, mask, segm, gain)
    phot = run_photometry(inp, cat["x"], cat["y"], cat["label"], corr_factor=1.0)
    kron = np.asarray(
        SourceCatalog(res.background.data_sub, SegmentationImage(segm), mask=mask).kron_flux, float
    )
    zp, _ = zero_point(clean, header, mask, segm, sdss, cat, phot, kron)

    row = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in zp.items()}
    row.update(
        file=str(path),
        SATURATE=float(header["SATURATE"]),
        masked_percent=round(100 * float(mask.mean()), 2),
        n_detected=len(cat),
        seconds=round(time.time() - t0),
    )
    ok = np.isfinite(row["ZP_ap"]) and row["n_ap"] >= 10 and row["ZP_ap_scatter"] < 0.1
    print(
        f"[{'PASS' if ok else 'FAIL'}] {band}: ZP_ap {row['ZP_ap']:.3f} +- {row['ZP_ap_err']:.3f} "
        f"(n {row['n_ap']}, scatter {row['ZP_ap_scatter']:.3f}, trend {row['ZP_ap_trend_mag_per_mag']:+.3f}); "
        f"ZP_kron {row['ZP_kron']:.3f} (n {row['n_kron']}); centroided {row['n_centroided']}; "
        f"SATURATE {row['SATURATE']:.0f}; masked {row['masked_percent']}%; {row['n_detected']} sources",
        flush=True,
    )
    return row


def main(argv: list[str]) -> None:
    bands = [b.lower() for b in argv] or ["r", "g", "i", "u"]
    sdss = Table.read(default_sdss_stars_path(), format="ascii.csv", comment="#")
    print(f"SDSS stars: {default_sdss_stars_path()} ({len(sdss)} rows)")
    report = {b: check_band(b, sdss) for b in bands}
    out = RESULT_DIR / "debug"
    out.mkdir(parents=True, exist_ok=True)
    (out / "zp_check.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(f"wrote {out / 'zp_check.json'}")


if __name__ == "__main__":
    main(sys.argv[1:])