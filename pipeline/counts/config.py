"""Parameters and published reference counts for number counts."""

import numpy as np

BIN = 0.5
MAG_EDGES = np.arange(18.0, 26.01, BIN)
SDSS_STAR_LIMIT = 21.5
C_MIN = 0.5
C_PLOT_MIN = 0.3
FIT_C_MIN = 0.7
MIN_GAL = 5
BREAK_MAG = 22.0
EUCLID = 0.6

YASUDA = np.array(
    [
        (18.25, 113.2, 16890),
        (18.75, 197.4, 29443),
        (19.25, 336.5, 50206),
        (19.75, 538.4, 80324),
        (20.25, 825.9, 123213),
        (20.75, 1216.0, 181428),
        (21.25, 1627.0, 242743),
    ]
)

METCALFE = np.array(
    [
        (21.25, 1825, 23),
        (21.75, 3275, 41),
        (22.25, 4700, 59),
        (22.75, 8050, 101),
        (23.25, 12275, 154),
        (23.75, 20400, 224),
        (24.25, 34700, 373),
        (24.75, 50100, 493),
        (25.25, 79400, 696),
        (25.75, 109600, 833),
    ]
)
R_TO_R_SHIFT = 0.25
R_TO_R_SHIFT_ERR = 0.05


# ---------------------------------------------------------------------------------------------
# Stage 4: data-side corrections for the model comparison (all bands)
# ---------------------------------------------------------------------------------------------

# Galactic extinction A_X = R_X E(B-V)_SFD (Schlafly & Finkbeiner 2011, Table 6, R_V = 3.1; the
# coefficients already include their recalibration of SFD). KPNO U uses the SDSS u coefficient.
# E(B-V)_SFD for the field: from the SWIRE Lockman Hole 100 micron intensity, I_100 = 0.38 MJy/sr
# (Lonsdale et al. 2003, Table 1), with the SFD calibration E(B-V) = 0.0184 I_100: 0.007 mag.
# Replace with the IRSA DUST value at RA 161.79, Dec +59.26 when available.
GALACTIC_EBV_SFD = 0.007
GALACTIC_EBV_SOURCE = "I_100 = 0.38 MJy/sr (Lonsdale et al. 2003) x 0.0184 (SFD 1998)"
EXTINCTION_R = {"u": 4.239, "g": 3.303, "r": 2.285, "i": 1.698}

# Cosmic (field-to-field) variance: sigma_cv^2 = n^2 A_w C, with w(theta) = A_w theta^-0.8 (theta in
# degrees) and C = <theta^-0.8> over pairs of points in the field (computed from the mask).
# A_w(1 deg) for R-limited samples, star-corrected: Roche & Eales (1999), Table 3, field e.
ROCHE_EALES_AW = np.array(
    [
        (21.0, 41.87e-4),
        (21.5, 33.50e-4),
        (22.0, 26.19e-4),
        (22.5, 22.82e-4),
        (23.0, 19.85e-4),
        (23.5, 19.72e-4),
    ]
)
AW_BRIGHT_SLOPE_DEX_PER_MAG = 0.25  # A_w falls by ~10 from I = 16 to 20 (Postman et al. 1998)
AW_DIFFERENTIAL_FACTOR = 1.0  # bins are narrower than magnitude-limited samples: A_w is a lower bound
# Typical faint-galaxy colours to map each band onto Roche & Eales' R (Vega): R = m_X - offset
BAND_TO_R_VEGA = {"u": 1.4, "g": 0.6, "r": 0.2, "i": -0.2}
CV_MONTE_CARLO_PAIRS = 400_000

# Published WHDF counts (Metcalfe et al. 2001, Tables 4, 7, 10, 13), corrected N per deg^2 per
# 0.5 mag, in the paper's Vega ccd bands. The u-band row 21.25-21.75 is printed as 101 corrected
# against 1010 raw: the raw value is used (no correction applies at that magnitude).
METCALFE_WHDF = {
    "u": np.array([(21.0, 1160), (21.5, 1010), (22.0, 1320), (22.5, 3180), (23.0, 5350), (23.5, 12250),
                   (24.0, 20900), (24.5, 27500), (25.0, 41700), (25.5, 50100), (26.0, 67600), (26.5, 100000)]),
    "b": np.array([(22.75, 3375), (23.25, 3825), (23.75, 9825), (24.25, 17575), (24.75, 27000), (25.25, 40400),
                   (25.75, 61000), (26.25, 73500), (26.75, 95500), (27.25, 129500), (27.75, 205000)]),
    "r": np.array([(21.25, 1825), (21.75, 3275), (22.25, 4700), (22.75, 8050), (23.25, 12275), (23.75, 20400),
                   (24.25, 34700), (24.75, 50100), (25.25, 79400), (25.75, 109600)]),
    "i": np.array([(20.25, 1175), (20.75, 3320), (21.25, 3870), (21.75, 5460), (22.25, 8640), (22.75, 15500),
                   (23.25, 21900), (23.75, 34700), (24.25, 42700), (24.75, 61700), (25.25, 85100)]),
}
# Which WHDF band to set beside each SWIRE band
WHDF_BAND_FOR = {"u": "u", "g": "b", "r": "r", "i": "i"}
