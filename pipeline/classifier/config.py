"""Parameters for star/galaxy separation (B2 lab)."""

# Centroid acceptance in pixel sigmas (r band: 9 * 11.15 ~ 100 ADU, the old fixed threshold).
CENTROID_MIN_PEAK_SIGMA = 9.0
R_SMALL, R_BIG = 2.5, 6.0
BIN = 0.5
MAG_RANGE = (19.0, 26.0)
N_SIGMA = 2.5
SEPARATION_SIGMA = 3.0
STAR_FIT_RANGE_MIN = 19.5
SDSS_STAR_LIMIT = 21.5
MATCH_PX = 2.0