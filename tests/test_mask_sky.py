"""Sky fit must adapt to count level, not a fixed r-band window."""

import numpy as np

from pipeline.mask.sky import fit_sky


def test_fit_sky_adapts_to_level():
    rng = np.random.default_rng(0)
    for level in (3000.0, 500.0, 0.0, -0.5):
        sky = rng.normal(level, 5.0, size=50_000)
        fit, sigma = fit_sky(sky)
        assert abs(fit - level) < 2.0
        assert 1.0 < sigma < 15.0