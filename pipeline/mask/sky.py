"""Global sky level from a histogram Gaussian fit (adaptive window)."""

import numpy as np
from scipy.optimize import curve_fit


def gauss(x: np.ndarray, a: float, mu: float, sigma: float) -> np.ndarray:
    return a * np.exp(-(x - mu) ** 2 / (2 * sigma**2))


def fit_sky_histogram(
    values: np.ndarray,
    lo: float,
    hi: float,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Return sky, sigma, bin centres, counts, and Gaussian fit parameters."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("no finite pixels for sky histogram")
    bin_width = max(1.0, (hi - lo) / 300.0)
    counts, edges = np.histogram(values, bins=np.arange(lo, hi + bin_width, bin_width))
    centres = 0.5 * (edges[:-1] + edges[1:])
    if counts.max() == 0:
        raise ValueError("empty sky histogram")
    mode = centres[np.argmax(counts)]
    use = centres <= mode + 5 * bin_width
    p, _ = curve_fit(gauss, centres[use], counts[use], p0=[counts.max(), mode, max(bin_width * 5, 1.0)])
    return float(p[1]), float(abs(p[2])), centres, counts, p


def _adaptive_window(values: np.ndarray) -> tuple[float, float]:
    p16, p50, p84 = np.percentile(values, [16, 50, 84])
    sigma = max(0.5 * (p84 - p16) / 1.349, 1e-3, abs(p50) * 1e-6 + 1e-3)
    lo = max(float(values.min()), p50 - 5 * sigma)
    hi = min(float(values.max()) + sigma, p50 + 5 * sigma)
    if hi <= lo + sigma:
        hi = lo + max(6 * sigma, 1.0)
    return lo, hi


def fit_sky(
    values: np.ndarray,
    lo: float | None = None,
    hi: float | None = None,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 100:
        med = float(np.median(values))
        mad = 1.4826 * np.median(np.abs(values - med))
        return med, max(mad, 1e-3)

    if lo is None or hi is None:
        lo, hi = _adaptive_window(values)

    try:
        sky, sigma, _, _, _ = fit_sky_histogram(values, lo, hi)
        if not np.isfinite(sky) or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("invalid Gaussian fit")
        return sky, sigma
    except (ValueError, RuntimeError, TypeError):
        p50 = float(np.percentile(values, 50))
        mad = 1.4826 * np.median(np.abs(values - p50))
        return p50, max(mad, 1e-3)