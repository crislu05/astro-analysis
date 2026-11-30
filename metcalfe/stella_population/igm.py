"""Mean intergalactic transmission of Madau (1995), ApJ 441, 18.

Lyman series line blanketing (Ly alpha to Ly delta) and photoelectric absorption by Lyman-limit
systems, as a function of observed wavelength and source redshift. Used by the [K+E] grids, as in
Metcalfe et al. (2001): "All models take account of Lyman-alpha forest/break absorption as
described by Madau (1995)."
"""

from __future__ import annotations

import numpy as np

LYMAN_LINES = ((1215.67, 3.6e-3), (1025.72, 1.7e-3), (972.537, 1.2e-3), (949.743, 9.3e-4))  # (A, A_j)
LYMAN_LIMIT_AA = 911.75


def madau_tau(observed_aa, z_source):
    lam = np.asarray(observed_aa, dtype=float)
    tau = np.zeros_like(lam)
    if z_source <= 0:
        return tau
    for line, coefficient in LYMAN_LINES:
        inside = lam < line * (1.0 + z_source)
        tau[inside] += coefficient * (lam[inside] / line) ** 3.46
    x_em = 1.0 + z_source
    x_c = lam / LYMAN_LIMIT_AA
    inside = x_c < x_em
    xc = x_c[inside]
    tau[inside] += (
        0.25 * xc**3 * (x_em**0.46 - xc**0.46)
        + 9.4 * xc**1.5 * (x_em**0.18 - xc**0.18)
        - 0.7 * xc**3 * (xc**-1.32 - x_em**-1.32)
        - 0.023 * (x_em**1.68 - xc**1.68)
    )
    return np.clip(tau, 0.0, 700.0)


def madau_transmission(observed_aa, z_source):
    """<exp(-tau_eff)> at observed wavelength(s) for a source at z_source."""
    return np.exp(-madau_tau(observed_aa, z_source))


def rest_frame_transmission(rest_aa, z_source):
    """The same transmission on a rest-frame wavelength grid of the source."""
    return madau_transmission(np.asarray(rest_aa, dtype=float) * (1.0 + z_source), z_source)
