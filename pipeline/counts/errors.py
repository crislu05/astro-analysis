"""Stage 4 corrections and systematic errors for the number counts.

- Galactic extinction: corrected magnitude m_0 = m - A_X, a constant shift of every bin.
- Zero-point error: sigma_ZP,j = n_j ln(10) gamma_j sigma_ZP, with gamma_j = d log n / dm.
- Cosmic variance: sigma_cv,j = n_j sqrt(A_w(m_j) C), C = <theta^-0.8> over the field.

The error budget per bin is sigma_j^2 = sigma_stat^2 + sigma_ZP^2 + sigma_cv^2, where sigma_stat is
the counts stage's Poisson, star-subtraction and completeness term.
"""

from __future__ import annotations

import numpy as np

from pipeline.counts import config


def extinction(band: str, ebv: float = config.GALACTIC_EBV_SFD) -> float:
    return config.EXTINCTION_R[band.lower()] * ebv


def angular_constraint_mask(mask, pix_deg: float, pairs: int = config.CV_MONTE_CARLO_PAIRS, seed: int = 1) -> float:
    """C = <theta^-0.8> [deg^-0.8] over random pairs of unmasked pixels (Monte Carlo)."""
    rng = np.random.default_rng(seed)
    good_y, good_x = np.nonzero(~np.asarray(mask, bool))
    a = rng.integers(0, len(good_x), pairs)
    b = rng.integers(0, len(good_x), pairs)
    theta = np.hypot(good_x[a] - good_x[b], good_y[a] - good_y[b]) * pix_deg
    theta = theta[theta > 0]
    return float(np.mean(theta**-0.8))


def angular_constraint_rectangle(width_deg: float, height_deg: float, pairs: int = config.CV_MONTE_CARLO_PAIRS, seed: int = 1) -> float:
    """The same for a rectangle (when the mask is not at hand)."""
    rng = np.random.default_rng(seed)
    p = rng.random((pairs, 4))
    theta = np.hypot((p[:, 0] - p[:, 1]) * width_deg, (p[:, 2] - p[:, 3]) * height_deg)
    theta = theta[theta > 0]
    return float(np.mean(theta**-0.8))


def correlation_amplitude(m_band, band: str):
    """A_w(1 deg) at magnitude m in band, via Roche & Eales (1999) in R (Vega)."""
    r_vega = np.asarray(m_band, float) - config.BAND_TO_R_VEGA[band.lower()]
    table_m, table_a = config.ROCHE_EALES_AW[:, 0], np.log10(config.ROCHE_EALES_AW[:, 1])
    log_a = np.interp(r_vega, table_m, table_a)
    bright = r_vega < table_m[0]
    log_a[bright] = table_a[0] + config.AW_BRIGHT_SLOPE_DEX_PER_MAG * (table_m[0] - r_vega[bright])
    return config.AW_DIFFERENTIAL_FACTOR * 10.0**log_a


def local_slope(centres, n, smooth_bins: int = 1):
    """gamma_j = d log10 n / dm from neighbouring bins (Euclidean 0.6 where undefined)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_n = np.where(n > 0, np.log10(n), np.nan)
    gamma = np.full(len(n), config.EUCLID)
    for j in range(len(n)):
        lo, hi = max(0, j - smooth_bins), min(len(n) - 1, j + smooth_bins)
        if hi > lo and np.isfinite(log_n[lo]) and np.isfinite(log_n[hi]):
            gamma[j] = (log_n[hi] - log_n[lo]) / (centres[hi] - centres[lo])
    return np.clip(gamma, 0.0, 1.0)


def add_stage4_columns(tab, band: str, zp_err: float, c_field: float, ebv: float = config.GALACTIC_EBV_SFD):
    """Add extinction-corrected magnitudes and the full error budget to a number_counts table."""
    centres = np.asarray(tab["mag"], float)
    n = np.asarray(tab["n_per_deg2"], float)
    stat = np.asarray(tab["n_err"], float)
    a_x = extinction(band, ebv)
    gamma = local_slope(centres, n)
    sigma_zp = np.abs(n) * np.log(10) * gamma * zp_err
    sigma_cv = np.abs(n) * np.sqrt(correlation_amplitude(centres - a_x, band) * c_field)
    tab["mag_lo_0"] = np.asarray(tab["mag_lo"], float) - a_x
    tab["mag_hi_0"] = np.asarray(tab["mag_hi"], float) - a_x
    tab["mag_0"] = centres - a_x
    tab["slope_local"] = gamma
    tab["n_err_stat"] = stat
    tab["n_err_zp"] = sigma_zp
    tab["n_err_cv"] = sigma_cv
    tab["n_err_total"] = np.sqrt(stat**2 + sigma_zp**2 + sigma_cv**2)
    tab.meta.update(
        {
            "extinction_A": a_x,
            "ebv_sfd": ebv,
            "ebv_source": config.GALACTIC_EBV_SOURCE,
            "zp_err": zp_err,
            "cv_constraint_C_deg^-0.8": c_field,
            "magnitudes": "mag_0 = mag - A_X (Galactic extinction corrected), AB",
        }
    )
    return tab
