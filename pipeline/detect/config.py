"""Default parameters for source detection on the KPNO mosaic."""

# Background and noise maps
BKG_BOX = (100, 100)
BKG_FILTER = (5, 5)
BKG_SIGMA_CLIP = 3.0

KERNEL_FWHM_PX = 4.0
KERNEL_SIZE = 9

DETECT_NSIGMA = 4.0
DETECT_NPIXELS = 8

DEBLEND = True
DEBLEND_NLEVELS = 32
DEBLEND_CONTRAST = 0.005

NEAR_MASK_PX = 3
DEFAULT_GAIN = 3.1

# Per-band detection background. The SWIRE i mosaic has sharp-edged patches
# (~100-200 px) of offset sky left by the archive stacking. The default grid
# (100 px boxes, 5x5 filter, ~500 px smoothing) cannot follow them, so they gave
# false detections (negative-image test: 4.1% in i against 0.07% in g).
# For these bands detection uses a two-pass background: sources found in a first
# pass are masked, each grown by max(min_grow, grow_factor x its equivalent
# radius), and the sky is re-estimated on a finer grid. This is used for
# detection only: aperture magnitudes use a local sky ring and calibrate's Kron
# fluxes use the default background, so magnitudes are unaffected.
DETECT_BKG_BY_BAND = {
    "i": {"box": 50, "filter": 3, "min_grow": 8, "grow_factor": 2.0, "exclude_percentile": 80},
}
