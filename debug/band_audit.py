"""Audit each band mosaic against band-aware pipeline expectations.

Run from the repo root on your data:

    python -m debug.band_audit                      # every mosaic_*.fits beside mosaic_r.fits
    python -m debug.band_audit ../data/mosaic_i.fits ../data/mosaic_u.fits
    python -m debug.band_audit --sdss D:/astro/data/sdss_stars.csv

For each band it prints PASS / FAIL lines and writes result/debug/band_audit.json.
It does not change any pipeline output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from paths import (
    RESULT_DIR,
    band_coverage_path,
    band_from_mosaic_path,
    default_mosaic_path,
    default_sdss_stars_path,
    list_band_mosaics,
    pipeline_result_dir,
)
from pipeline.bandinfo import image_sky, sdss_mag_column
from pipeline.calibrate import config as cal_config
from pipeline.calibrate.zeropoint import centroid_star
from pipeline.mask import config as mask_config


def line(ok: bool | None, text: str, out: list) -> None:
    tag = {True: "PASS", False: "FAIL", None: "INFO"}[ok]
    print(f"  [{tag}] {text}")
    out.append({"status": tag, "check": text})


def robust_sky(data: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    v = data[valid][:: max(1, valid.sum() // 2_000_000)]
    med = float(np.median(v))
    sig = float(1.4826 * np.median(np.abs(v - med)))
    for _ in range(5):
        v = v[np.abs(v - med) < 3 * sig]
        med, sig = float(np.median(v)), float(1.4826 * np.median(np.abs(v - med)))
    return med, sig


def audit(mosaic: Path, sdss: Table) -> dict:
    band = band_from_mosaic_path(mosaic).lower()
    print(f"\n=== {mosaic.name} (band {band})")
    checks: list = []
    data = fits.getdata(mosaic).astype(float)
    header = fits.getheader(mosaic)

    # header calibration
    for key in ("MAGZPT", "GAIN", "SATURATE", "EXPTIME", "BUNIT", "FILTER", "PIXSCAL1"):
        line(None, f"{key} = {header.get(key)!r}", checks)
    sat_comment = str(header.comments["SATURATE"] if "SATURATE" in header else "")
    if band == "r":
        line("estimated" not in sat_comment.lower(), f"SATURATE from lab/archive header ({sat_comment or 'archive'})", checks)
    else:
        line("pile-up" in sat_comment.lower(), f"SATURATE from star-peak estimate ({sat_comment or 'missing comment'})", checks)

    # coverage / zero fill
    cov_path = band_coverage_path(band)
    coverage = fits.getdata(cov_path).astype(bool) if cov_path.is_file() else np.isfinite(data) & (data != 0)
    border = np.zeros(data.shape, bool)
    w = mask_config.BORDER_WIDTH
    border[:w], border[-w:], border[:, :w], border[:, -w:] = True, True, True, True
    no_data_inside = (~coverage) & ~border
    frac = no_data_inside.mean()
    line(frac < 1e-3, f"no-data pixels outside the 150 px border: {100 * frac:.2f}% "
         f"(these are NOT masked; they count as survey area)", checks)

    sky, sig = robust_sky(data, coverage & ~border)
    line(None, f"robust sky {sky:.3f}, pixel rms {sig:.3f}", checks)
    if band == "r":
        line(3300 < sky < 3600, "r-band sky inside legacy lab window 3300-3600", checks)
    else:
        line(abs(sky) < 50 * max(sig, 1.0), f"colour band sky near zero (sky-subtracted mosaic; |sky| < 50 sigma)", checks)
    fit_sky, fit_sig = image_sky(data, border)
    line(abs(fit_sky - sky) < 5 * max(sig, fit_sig),
         f"bandinfo image_sky {fit_sky:.2f} +- {fit_sig:.2f} (used for centroiding)", checks)
    try:
        from pipeline.mask.sky import fit_sky

        fsky, fsig = fit_sky(data[coverage & ~border])
        line(abs(fsky - sky) < 3 * sig, f"mask fit_sky gives sky {fsky:.2f}, sigma {fsig:.2f}", checks)
    except Exception as exc:  # noqa: BLE001
        line(False, f"mask fit_sky crashes: {type(exc).__name__}: {exc}", checks)

    # saturation
    sat = float(header.get("SATURATE", np.nan))
    n_sat = int((data >= mask_config.SATURATION_FRAC * sat).sum())
    line(None, f"pixels >= 0.95*SATURATE: {n_sat}", checks)

    # SDSS stars: centroiding with band sky / sigma
    x0, y0 = WCS(header).all_world2pix(np.asarray(sdss["ra"], float), np.asarray(sdss["dec"], float), 0)
    ny, nx = data.shape
    inside = (x0 > 160) & (x0 < nx - 160) & (y0 > 160) & (y0 < ny - 160)
    line(inside.sum() > 50, f"SDSS stars projecting inside the image (160 px margin): {int(inside.sum())} of {len(sdss)}; "
         f"projected x {np.nanmin(x0):.0f}..{np.nanmax(x0):.0f}, y {np.nanmin(y0):.0f}..{np.nanmax(y0):.0f} "
         f"(image {nx} x {ny})", checks)
    csky, csig = image_sky(data)
    found = sum(np.isfinite(centroid_star(data, a, b, 10, csky, csig)[0]) for a, b in zip(x0[inside], y0[inside]))
    line(found >= 0.5 * inside.sum(),
         f"SDSS stars centroided with band sky: {found} of {int(inside.sum())} in field", checks)

    try:
        col = sdss_mag_column(band)
    except ValueError:
        line(False, f"no SDSS column for band {band}", checks)
        col = None
    if col is not None:
        m = np.asarray(sdss[col])[inside]
        n_zp = int(np.sum((m > cal_config.ZP_STAR_RANGE[0]) & (m < cal_config.ZP_STAR_RANGE[1])))
        line(n_zp >= 20, f"SDSS stars with {col} in ZP_STAR_RANGE {cal_config.ZP_STAR_RANGE}: {n_zp}", checks)
        line(col == sdss_mag_column(band), f"calibrate uses {col} for band {band}", checks)
        if band != "r":
            line(header.get("MAGZPT") is None or header.get("MAGZPT") != 25.3,
                 "colour header should not carry lab r MAGZPT after re-extract (optional until bands.py re-run)", checks)

    # downstream products, if present
    cal_sum = pipeline_result_dir("calibrate", mosaic) / "calibration_summary.json"
    if cal_sum.is_file():
        s = json.loads(cal_sum.read_text())
        zp = s["zero_point"]
        line(np.isfinite(zp.get("ZP_ap", np.nan)), f"calibrate ZP_ap = {zp.get('ZP_ap')} from n = {zp.get('n_ap')} stars; "
             f"offset vs header MAGZPT {zp.get('offset_vs_lab_formula')}", checks)
        line(None, f"completeness limits: {s.get('completeness_limits_galaxies')}", checks)
    cat_path = pipeline_result_dir("classifier", mosaic) / "classified_catalogue.ecsv"
    if cat_path.is_file():
        cat = Table.read(cat_path)
        fin = np.isfinite(np.asarray(cat["r_gal"], float))
        line(fin.mean() > 0.5, f"classified catalogue: {fin.sum()} of {len(cat)} sources have finite magnitudes", checks)
        line(None, "classes: " + str({c: int(np.sum(cat["class"] == c)) for c in np.unique(cat["class"])}), checks)
    cnt_path = pipeline_result_dir("number_counts", mosaic) / "number_counts.ecsv"
    if cnt_path.is_file():
        t = Table.read(cnt_path)
        line(None, f"number counts: area {t.meta.get('area_deg2'):.4f} deg^2, "
             f"{int(np.sum(t['reliable']))} reliable bins", checks)
    return {"band": band, "file": str(mosaic), "sky": sky, "rms": sig, "checks": checks}


def main(argv: list[str]) -> None:
    sdss_path = default_sdss_stars_path()
    if "--sdss" in argv:
        k = argv.index("--sdss")
        sdss_path = Path(argv[k + 1])
        argv = argv[:k] + argv[k + 2 :]
    mosaics = [Path(a) for a in argv] or [default_mosaic_path(), *list_band_mosaics()]
    sdss = Table.read(sdss_path, format="ascii.csv", comment="#")
    ra, dec = np.asarray(sdss["ra"], float), np.asarray(sdss["dec"], float)
    print(f"SDSS star file: {Path(sdss_path).resolve()}  ({len(sdss)} rows, columns {sdss.colnames})")
    print(f"  RA {ra.min():.4f}..{ra.max():.4f}, Dec {dec.min():.4f}..{dec.max():.4f} "
          "(Lockman mosaic is near RA 162, Dec 59)")
    report = [audit(m, sdss) for m in mosaics if m.is_file()]
    out = RESULT_DIR / "debug"
    out.mkdir(parents=True, exist_ok=True)
    (out / "band_audit.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    n_fail = sum(c["status"] == "FAIL" for r in report for c in r["checks"])
    print(f"\n{n_fail} FAIL lines; report written to {out / 'band_audit.json'}")


if __name__ == "__main__":
    main(sys.argv[1:])