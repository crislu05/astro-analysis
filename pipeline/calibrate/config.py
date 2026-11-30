"""Default parameters for photometric calibration (B2 lab)."""

import numpy as np

# Centroid acceptance: cutout peak must exceed sky by this many pixel sigmas
# (r band: 13.5 * 11.15 ~ 150 ADU, the old fixed threshold).
CENTROID_MIN_PEAK_SIGMA = 13.5
SAT_FRAC = 0.8
ZP_STAR_RANGE = (17.0, 20.0)
KRON_STAR_RANGE = (19.0, 21.5)
EDGE_ZONE_PX = 450
INJ_MAGS = np.arange(21.0, 26.01, 0.5)
INJ_MIN_SEP = 60.0
MATCH_RADIUS = 3.0
SIZE_SAMPLE_RANGE = (21.0, 23.5)
SERSIC_N = 1.0
OVERSAMPLE = 5
BIAS_MIN_COMPLETENESS = 0.8
AP_CORR_FACTOR = 1.88

# Per-band overrides of the settings above, e.g.
#     "u": {"ZP_STAR_RANGE": (16.0, 19.5)},
# None are needed at present: the u failures were caused by a wrong SATURATE
# in mosaic_u.fits (57 instead of ~10,000; fixed by debug/fix_saturate.py).
BAND_OVERRIDES: dict[str, dict] = {}


def for_band(name: str, band: str):
    """Setting `name` for this band: the override if there is one, else the default."""
    return BAND_OVERRIDES.get(band.lower(), {}).get(name, globals()[name])