"""Build mask, detect sources, validate, and write results."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from astropy.io import fits

from paths import band_from_mosaic_path, default_mask_path, default_mosaic_path, fits_product_path, pipeline_result_dir
from pipeline.detect import config as dconfig
from pipeline.detect import detect
from pipeline.detect.plots import save_validation_plots
from pipeline.detect.psf import measure_stellar_fwhm
from pipeline.detect.util import instrumental_mag
from pipeline.detect.validation import (
    detection_summary,
    injection_recovery,
    run_negative_image_test,
    spatial_uniformity,
)
from pipeline.mask.io import load_mosaic
from pipeline.detect.background import detection_background_settings
from pipeline.mask import build_mask_state
from pipeline.bandinfo import effective_gain, instrumental_zero_point

_t0 = time.time()


def log(*args) -> None:
    print(f"[{time.time() - _t0:6.1f}s]", *args, flush=True)


def run_detect_validation(mosaic: Path, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    data, header = load_mosaic(mosaic)
    gain = effective_gain(header)
    zp, _, zp_from_header = instrumental_zero_point(header)
    if not zp_from_header:
        log(f"no MAGZPT in header: magnitudes here use a nominal ZP {zp} (instrumental; calibrate.py sets the real one)")
    pix_arcsec = float(header.get("PIXSCAL1", 0.258))
    results: dict = {
        "zero_point": zp,
        "zero_point_from_header": zp_from_header,
        "gain": gain if np.isfinite(gain) else None,
    }

    state = build_mask_state(data, header)
    mask = state.mask
    good_px = int((~mask).sum())
    area_deg2 = good_px * (pix_arcsec / 3600) ** 2
    results["mask"] = {
        "masked_percent": round(100 * mask.mean(), 2),
        "good_pixels": good_px,
        "good_area_deg2": round(area_deg2, 5),
    }
    log(f"mask built: {100 * mask.mean():.1f}% masked, good area {area_deg2:.4f} deg^2")
    # Save the mask so photometry, calibrate, classifier and counts reuse it.
    fits.PrimaryHDU(mask.astype(np.uint8)).writeto(default_mask_path(outdir), overwrite=True)

    band = band_from_mosaic_path(Path(mosaic))
    res = detect(data, mask, gain=gain, band=band)
    if detection_background_settings(band):
        log(f"band {band}: two-pass source-masked detection background {detection_background_settings(band)}")
    cat = res.catalogue
    cat["mag"] = instrumental_mag(cat["flux"], zp)
    cat.write(outdir / "catalogue.ecsv", overwrite=True)
    seg_data = (
        res.segmentation.segm.data.astype(np.int32)
        if res.segmentation.segm is not None
        else np.zeros(data.shape, dtype=np.int32)
    )
    seg_path = fits_product_path(outdir / "segmentation.fits")
    fits.PrimaryHDU(seg_data).writeto(seg_path, overwrite=True)
    (outdir / "segmentation.fits.path").write_text(str(seg_path.resolve()) + "\n", encoding="utf-8")
    n_real = len(cat)
    results["detection"] = detection_summary(res, area_deg2, good_px)
    log(f"detected {n_real} sources")

    saturate = float(header["SATURATE"]) if "SATURATE" in header else None
    stellar_fwhm, fwhm_fits = measure_stellar_fwhm(data, cat, saturate=saturate)
    results["psf"] = {
        "n_stars_fitted": len(fwhm_fits),
        "stellar_fwhm_px": round(stellar_fwhm, 2),
        "stellar_fwhm_arcsec": round(stellar_fwhm * pix_arcsec, 2),
        "fwhm_p10_p90_px": [round(float(v), 2) for v in np.percentile(fwhm_fits, [10, 90])]
        if len(fwhm_fits)
        else [],
    }
    log(f"stellar FWHM ~ {stellar_fwhm:.2f} px ({stellar_fwhm * pix_arcsec:.2f} arcsec)")

    neg_block, neg_cat = run_negative_image_test(data, mask, res.background, gain, zp, n_real, good_px)
    results["negative_test"] = neg_block
    log(
        f"negative image: {neg_block['n_false']} detections "
        f"({100 * neg_block['n_false'] / n_real:.2f}% of real)"
    )

    rec_rows, limits = injection_recovery(
        data, mask, cat, res.background, gain, zp, stellar_fwhm, log
    )
    results["injection"] = rec_rows
    results["completeness_limits"] = limits
    log(f"90% complete to m={limits['mag_90']:.2f}, 50% to m={limits['mag_50']:.2f}")

    mag_90 = limits["mag_90"] if np.isfinite(limits["mag_90"]) else 99.0
    results["uniformity"] = spatial_uniformity(data, mask, cat, res.background, mag_90)
    log("uniformity:", results["uniformity"])

    (outdir / "validation.json").write_text(
        json.dumps(results, indent=1), encoding="utf-8"
    )
    save_validation_plots(
        outdir, data, mask, res, cat, neg_cat, rec_rows, results, zp
    )
    log("done")


def main(argv: list[str] | None = None) -> None:
    global _t0
    _t0 = time.time()
    parser = argparse.ArgumentParser(
        description="Mask, detect sources on the mosaic, and run validation checks.",
    )
    parser.add_argument(
        "mosaic",
        nargs="?",
        type=Path,
        default=None,
        help=f"Input FITS (default: {default_mosaic_path()})",
    )
    parser.add_argument(
        "-o",
        "--outdir",
        type=Path,
        default=None,
        help="Output directory (default: result/detect/<band> from mosaic filename)",
    )
    args = parser.parse_args(argv)
    args.mosaic = args.mosaic or default_mosaic_path()
    if not args.mosaic.is_file():
        raise SystemExit(f"mosaic not found: {args.mosaic}")
    outdir = args.outdir or pipeline_result_dir("detect", args.mosaic)
    print(f"Output: {outdir}")
    run_detect_validation(args.mosaic, outdir)


if __name__ == "__main__":
    main()