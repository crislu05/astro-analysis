"""PSF size from isolated stars in the catalogue."""

import warnings
from collections import Counter

import numpy as np
from astropy.modeling import fitting, models
from astropy.modeling.fitting import NonFiniteValueError
from astropy.table import Table
from astropy.utils.exceptions import AstropyUserWarning

FWHM_PER_SIGMA = 2.3548


def measure_stellar_fwhm(
    data: np.ndarray,
    cat: Table,
    n_stars: int = 40,
    half: int = 12,
    saturate: float | None = None,
):
    """Median Gaussian FWHM (px) of bright, round, unsaturated stars.

    saturate is the band's SATURATE level; stars peaking above half of it are skipped.
    Returns (median_fwhm, array_of_fwhm) and prints why stars were dropped.
    """
    peak_limit = 0.5 * saturate if saturate else 20000.0
    snr = np.asarray(cat["snr"], float)
    shape_ok = (
        ~np.asarray(cat["near_mask"], bool)
        & (np.asarray(cat["ellipticity"]) < 0.1)
        & (np.asarray(cat["peak"]) < peak_limit)
    )
    # snr > 80 suits r band; shallow bands (u) have no sources that bright,
    # so fall back to the snr of the 3*n_stars-th brightest round source (floor 20).
    snr_min = 80.0
    if np.sum(shape_ok & (snr > snr_min)) < n_stars:
        ranked = np.sort(snr[shape_ok])[::-1]
        snr_min = max(20.0, float(ranked[min(3 * n_stars, len(ranked)) - 1])) if len(ranked) else 20.0
    keep = shape_ok & (snr > snr_min)
    print(
        f"PSF: max snr {np.nanmax(snr):.1f}, {int(shape_ok.sum())} round unmasked unsaturated, "
        f"snr cut {snr_min:.1f}, {int(keep.sum())} candidates",
        flush=True,
    )
    sel = cat[keep]
    sel.sort("fwhm")
    fitter = fitting.TRFLSQFitter()
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    rejected = Counter()
    fw = []
    for row in sel[:n_stars]:
        x, y = int(round(row["x"])), int(round(row["y"]))
        cut = data[y - half : y + half + 1, x - half : x + half + 1].astype(float, copy=False)
        if cut.shape != xx.shape or not np.isfinite(cut).all():
            rejected["bad_cutout"] += 1
            continue
        med = float(np.median(cut))
        amp = float(cut.max() - med)
        if amp <= 0:
            rejected["no_peak"] += 1
            continue

        sigma_guess = float(row["fwhm"]) / FWHM_PER_SIGMA
        if not np.isfinite(sigma_guess) or sigma_guess <= 0:
            sigma_guess = 2.0
        star = models.Gaussian2D(amp, 0, 0, sigma_guess, sigma_guess)
        star.amplitude.bounds = (0, None)
        star.x_mean.bounds = (-3, 3)
        star.y_mean.bounds = (-3, 3)
        star.x_stddev.bounds = (0.3, half / 2)
        star.y_stddev.bounds = (0.3, half / 2)
        model = star + models.Const2D(med)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", AstropyUserWarning)
                p = fitter(model, xx, yy, cut)
        except (ValueError, TypeError, NonFiniteValueError):
            rejected["fit_failed"] += 1
            continue

        sx, sy = float(p.x_stddev_0.value), float(p.y_stddev_0.value)
        if not np.isfinite((sx, sy)).all() or sx <= 0 or sy <= 0:
            rejected["bad_width"] += 1
            continue
        fw.append(FWHM_PER_SIGMA * np.sqrt(sx * sy))

    fw = np.array(fw)
    print(
        f"PSF stars: {len(sel)} passed the cuts (peak < {peak_limit:.1f}), "
        f"{len(fw)} fitted, rejected {dict(rejected)}",
        flush=True,
    )
    stellar = float(np.median(fw)) if len(fw) else float("nan")
    return stellar, fw
