"""SWIRE passbands: KPNO Mosaic-1 filter curves and their published properties.

The filter curves are the SVO Filter Profile Service files (filter transmission only),
saved in data/filters/. The FILTER values are those in the mosaic headers
(debug/read_headers.py). The SVO properties are the checks in validate.py.
"""

from __future__ import annotations

from dataclasses import dataclass

from paths import REPO_DATA_DIR

FILTER_DIR = REPO_DATA_DIR / "filters"

AB_ZERO_POINT_JY = 3631.0
SPEED_OF_LIGHT_AA_S = 2.99792458e18
AB_MAG_OF_1_CGS = -48.60  # m_AB = -2.5 log10(f_nu / erg s^-1 cm^-2 Hz^-1) - 48.60

# Optional system-response factors S = T x QE x atmosphere. Leave None to use the filter
# transmission alone (a stated deviation: a few hundredths of a mag, most in U).
CCD_QE_FILE = None  # two columns: wavelength [A], quantum efficiency
ATMOSPHERE_FILE = None  # two columns: wavelength [A], transmission at the observed airmass
OBSERVED_AIRMASS = 1.207  # mosaic headers


@dataclass(frozen=True)
class Passband:
    key: str  # pipeline band name
    label: str  # for tables and plots
    file: str
    header_filter: str  # FILTER card of the mosaics
    kpno_id: str
    svo_id: str
    svo_lambda_mean_aa: float
    svo_width_eff_aa: float
    svo_zp_nu_jy: float  # Vega flux density in the band, SVO


SWIRE_PASSBANDS = (
    Passband("u", "U", "KPNO_Mosaic.U.dat", "U k1001", "k1001", "KPNO/Mosaic.U", 3584.07, 592.73, 1645.84),
    Passband("g", "g'", "KPNO_MOSAIC.g_sdss.dat", "g SDSS k1017", "k1017", "KPNO/MOSAIC.g_sdss", 4756.39, 1302.67, 4023.85),
    Passband("r", "r'", "KPNO_MOSAIC.r_sdss.dat", "r SDSS 1018", "k1018", "KPNO/MOSAIC.r_sdss", 6287.62, 1382.58, 3155.34),
    Passband("i", "i'", "KPNO_MOSAIC.i_sdss.dat", "i SDSS k1019", "k1019", "KPNO/MOSAIC.i_sdss", 7714.66, 1431.03, 2523.89),
)
PASSBANDS_BY_KEY = {band.key: band for band in SWIRE_PASSBANDS}

# Checks
LAMBDA_MEAN_TOLERANCE_AA = 1.0
WIDTH_TOLERANCE_AA = 2.0
AB_OFFSET_TOLERANCE_MAG = 0.03  # our Vega spectrum and energy counting against SVO's
