"""2D background and rms maps, estimated with the artefact mask applied."""

from dataclasses import dataclass

import numpy as np
from astropy.stats import SigmaClip
from photutils.background import Background2D, MedianBackground, StdBackgroundRMS

from pipeline.detect import config


@dataclass
class BackgroundResult:
    background: np.ndarray
    rms: np.ndarray
    data_sub: np.ndarray


def estimate_background(data: np.ndarray, mask: np.ndarray) -> BackgroundResult:
    """Smooth sky and local noise maps. Masked pixels are ignored."""
    bkg = Background2D(
        data,
        box_size=config.BKG_BOX,
        filter_size=config.BKG_FILTER,
        mask=mask,
        sigma_clip=SigmaClip(sigma=config.BKG_SIGMA_CLIP),
        bkg_estimator=MedianBackground(),
        bkgrms_estimator=StdBackgroundRMS(),
    )
    return BackgroundResult(
        background=bkg.background,
        rms=bkg.background_rms,
        data_sub=data - bkg.background,
    )


def scaled_source_mask(segm_data: np.ndarray, min_grow: int, grow_factor: float) -> np.ndarray:
    """Segments grown by max(min_grow, grow_factor x equivalent radius) pixels each,
    so the faint outer light of large galaxies is masked too."""
    from scipy import ndimage

    out = np.zeros(segm_data.shape, bool)
    for label, sl in enumerate(ndimage.find_objects(segm_data), start=1):
        if sl is None:
            continue
        seg = segm_data[sl] == label
        grow = int(max(min_grow, grow_factor * np.sqrt(seg.sum() / np.pi)))
        ys = slice(max(0, sl[0].start - grow), min(segm_data.shape[0], sl[0].stop + grow))
        xs = slice(max(0, sl[1].start - grow), min(segm_data.shape[1], sl[1].stop + grow))
        seg = segm_data[ys, xs] == label
        out[ys, xs] |= ndimage.distance_transform_edt(~seg) <= grow
    return out


def detection_background_settings(band: str | None) -> dict | None:
    return config.DETECT_BKG_BY_BAND.get(str(band).lower()) if band else None


def estimate_detection_background(
    data: np.ndarray, mask: np.ndarray, band: str | None = None
) -> BackgroundResult:
    """Background for source detection.

    Same as estimate_background unless the band has DETECT_BKG_BY_BAND settings:
    then a two-pass, source-masked, finer-grid background (see detect/config.py).
    """
    coarse = estimate_background(data, mask)
    settings = detection_background_settings(band)
    if not settings:
        return coarse
    from pipeline.detect.segment import segment

    first = segment(coarse.data_sub, coarse.rms, mask)
    if first.segm is None:
        return coarse
    sources = scaled_source_mask(first.segm.data, settings["min_grow"], settings["grow_factor"])
    bkg = Background2D(
        data,
        box_size=(settings["box"], settings["box"]),
        filter_size=(settings["filter"], settings["filter"]),
        mask=mask | sources,
        sigma_clip=SigmaClip(sigma=config.BKG_SIGMA_CLIP),
        bkg_estimator=MedianBackground(),
        bkg_rms_estimator=StdBackgroundRMS(),
        exclude_percentile=settings["exclude_percentile"],
    )
    return BackgroundResult(
        background=bkg.background,
        rms=bkg.background_rms,
        data_sub=data - bkg.background,
    )