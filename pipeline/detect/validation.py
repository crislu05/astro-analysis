"""Detection validation checks (negative image, injection, uniformity)."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

from pipeline.detect import config as dconfig
from pipeline.detect import detect
from pipeline.detect.background import BackgroundResult
from pipeline.detect.pipeline import DetectionResult
from pipeline.detect.synthetic import add_gaussian, match, random_positions
from pipeline.detect.util import expected_white_noise_ratio, instrumental_mag
from pipeline.shared_arrays import SharedArrays


def run_negative_image_test(
    data: np.ndarray,
    mask: np.ndarray,
    bkg: BackgroundResult,
    gain: float,
    zp: float,
    n_real: int,
    good_px: int,
) -> tuple[dict, object]:
    neg = 2 * bkg.background - data
    neg_bkg = BackgroundResult(bkg.background, bkg.rms, neg - bkg.background)
    neg_cat = detect(neg, mask, gain=gain, background=neg_bkg).catalogue
    n_neg = len(neg_cat)
    neg_mag = instrumental_mag(neg_cat["flux"], zp)
    block = {
        "n_false": n_neg,
        "false_fraction": round(n_neg / n_real, 4) if n_real else 0.0,
        "false_per_mpix": round(n_neg / (good_px / 1e6), 2),
        "false_near_mask": int(np.sum(neg_cat["near_mask"])),
        "false_mags": [round(float(m), 2) for m in np.sort(neg_mag)],
    }
    return block, neg_cat


# ---- injection test, run in parallel worker processes ----------------------
#
# Each magnitude step is independent (own seed), so steps are spread over a
# ProcessPoolExecutor. The big arrays go to each worker once, through the pool
# initializer, and each step returns only a small dict.
# Set INJECT_WORKERS=1 to run serially (e.g. when several bands run at once).

N_PER_RUN = 300

_w: dict = {}  # per-worker copy of the arrays the injection step needs


def _init_worker(arrays, real_x, real_y, gain, fwhm_inj, zp):
    """arrays: dict of numpy arrays (serial run) or shared-memory specs (worker)."""
    import warnings

    from pipeline.shared_arrays import attach

    warnings.filterwarnings("ignore", message=".*deprecated in version.*")
    if not isinstance(next(iter(arrays.values())), np.ndarray):
        arrays = attach(arrays)
    _w.update(arrays)
    _w.update(real_x=real_x, real_y=real_y, gain=gain, fwhm_inj=fwhm_inj, zp=zp)


def _inject_one(k: int, m_in: float) -> dict:
    flux_in = 10 ** ((_w["zp"] - m_in) / 2.5)
    pos = random_positions(N_PER_RUN, _w["allowed"], min_sep=40, seed=100 + k)
    img = _w["data"].copy()
    for x, y in pos:
        add_gaussian(img, x, y, flux_in, _w["fwhm_inj"])
    inj_bkg = BackgroundResult(_w["background"], _w["rms"], img - _w["background"])
    c = detect(img, _w["mask"], gain=_w["gain"], background=inj_bkg, light_catalogue=True).catalogue
    cx, cy = np.asarray(c["x"]), np.asarray(c["y"])
    idx = match(pos[:, 0], pos[:, 1], cx, cy, radius=2.0)
    found = idx >= 0
    pre = match(pos[:, 0], pos[:, 1], _w["real_x"], _w["real_y"], radius=2.0) >= 0
    clean = found & ~pre
    dpos = np.hypot(cx[idx[clean]] - pos[clean, 0], cy[idx[clean]] - pos[clean, 1])
    fratio = np.asarray(c["flux"])[idx[clean]] / flux_in
    return {
        "mag": float(m_in),
        "flux": float(flux_in),
        "n": int(len(pos)),
        "completeness": float(found.mean()),
        "completeness_err": float(np.sqrt(found.mean() * (1 - found.mean()) / len(pos))),
        "median_pos_err_px": float(np.median(dpos)) if len(dpos) else float("nan"),
        "median_flux_ratio": float(np.median(fratio)) if len(fratio) else float("nan"),
        "flux_ratio_p16": float(np.percentile(fratio, 16)) if len(fratio) else float("nan"),
        "flux_ratio_p84": float(np.percentile(fratio, 84)) if len(fratio) else float("nan"),
    }


def _n_workers(n_steps: int) -> int:
    env = os.environ.get("INJECT_WORKERS")
    if env:
        return max(1, int(env))
    return max(1, min(n_steps, 6, (os.cpu_count() or 2) - 1))


def injection_recovery(
    data: np.ndarray,
    mask: np.ndarray,
    cat,
    bkg: BackgroundResult,
    gain: float,
    zp: float,
    stellar_fwhm: float,
    log,
) -> tuple[list[dict], dict]:
    fwhm_inj = stellar_fwhm if np.isfinite(stellar_fwhm) else dconfig.KERNEL_FWHM_PX
    # Grid follows this band's catalogue: from its bright end to 1.5 mag past its faint end,
    # so the completeness curve actually crosses 90% and 50% in every band.
    cat_mag = np.asarray(cat["mag"], float)
    cat_mag = cat_mag[np.isfinite(cat_mag)]
    lo = np.floor(4 * np.percentile(cat_mag, 1)) / 4 if len(cat_mag) else 14.0
    hi = np.ceil(4 * (np.percentile(cat_mag, 99) + 1.5)) / 4 if len(cat_mag) else 19.75
    mags_inj = np.arange(lo, hi + 0.01, 0.25)

    allowed = ~ndimage.binary_dilation(mask, iterations=10)
    arrays = dict(data=data, mask=mask, background=bkg.background, rms=bkg.rms, allowed=allowed)
    scalars = (np.asarray(cat["x"]), np.asarray(cat["y"]), gain, fwhm_inj, zp)
    n_workers = _n_workers(len(mags_inj))
    log(f"injection grid m = {lo:.2f} to {hi:.2f} ({len(mags_inj)} steps, {n_workers} worker processes)")

    rec_rows = []
    if n_workers == 1:
        _init_worker(arrays, *scalars)
        for k, m_in in enumerate(mags_inj):
            rec_rows.append(_inject_one(k, m_in))
            log(f"  inject m={m_in:.2f}: completeness {rec_rows[-1]['completeness']:.2f}")
    else:
        # big arrays go through shared memory, not the worker start-up pipe
        with SharedArrays(**arrays) as shared, ProcessPoolExecutor(
            max_workers=n_workers, initializer=_init_worker, initargs=(shared.specs, *scalars)
        ) as pool:
            futures = [pool.submit(_inject_one, k, m) for k, m in enumerate(mags_inj)]
            for f in futures:  # results come back in grid order
                rec_rows.append(f.result())
                log(f"  inject m={rec_rows[-1]['mag']:.2f}: completeness {rec_rows[-1]['completeness']:.2f}")

    comp = np.array([r["completeness"] for r in rec_rows])

    def mag_at(level):
        below = np.where(comp < level)[0]
        if len(below) == 0 or below[0] == 0:
            return float("nan")
        i = below[0]
        return float(np.interp(level, [comp[i], comp[i - 1]], [mags_inj[i], mags_inj[i - 1]]))

    limits = {"mag_90": round(mag_at(0.9), 2), "mag_50": round(mag_at(0.5), 2)}
    return rec_rows, limits


def spatial_uniformity(
    data: np.ndarray,
    mask: np.ndarray,
    cat,
    bkg: BackgroundResult,
    mag_90: float,
) -> dict:
    ny, nx = data.shape
    xs, ys = np.asarray(cat["x"]), np.asarray(cat["y"])
    yy, xx = np.mgrid[0:ny, 0:nx]
    edge_dist = np.minimum.reduce([xx, nx - 1 - xx, yy, ny - 1 - yy])
    zones = {"edge (150 to 450 px from border)": (150, 450), "inner (> 450 px)": (450, 10**6)}
    m_bright = np.asarray(cat["mag"]) < mag_90
    uni = {}
    src_edge = edge_dist[
        np.clip(ys.round().astype(int), 0, ny - 1),
        np.clip(xs.round().astype(int), 0, nx - 1),
    ]
    for name, (lo, hi) in zones.items():
        zone = (edge_dist >= lo) & (edge_dist < hi) & ~mask
        in_zone = (src_edge >= lo) & (src_edge < hi)
        uni[name] = {
            "good_px": int(zone.sum()),
            "median_rms": round(float(np.median(bkg.rms[zone])), 2),
            "density_all_per_mpix": round(in_zone.sum() / (zone.sum() / 1e6), 1),
            "density_bright_per_mpix": round((in_zone & m_bright).sum() / (zone.sum() / 1e6), 1),
        }
    return uni


def detection_summary(res: DetectionResult, area_deg2: float, good_px: int) -> dict:
    cat = res.catalogue
    n_real = len(cat)
    return {
        "n_sources": n_real,
        "density_per_deg2": round(n_real / area_deg2) if area_deg2 else 0,
        "filter_noise_ratio": round(res.segmentation.filter_noise_ratio, 3),
        "white_noise_ratio_expected": round(expected_white_noise_ratio(), 3),
        "n_near_mask": int(np.sum(cat["near_mask"])),
        "median_snr": round(float(np.median(cat["snr"])), 1) if n_real else 0.0,
        "nsigma": dconfig.DETECT_NSIGMA,
        "npixels": dconfig.DETECT_NPIXELS,
        "kernel_fwhm_px": dconfig.KERNEL_FWHM_PX,
        "good_pixels": good_px,
    }