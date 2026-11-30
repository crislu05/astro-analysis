"""Evolving count integral in band X:

    n_X(m) = sum_i int_0^{z_f} phi_i( m - DM(z) - [K+E]_{i,X}(z) + (b - X)_{0,i} ) dV/dz dz

phi_i is the rest-frame b_J Schechter function of type i; m is a Vega magnitude in X.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metcalfe.cosmology.config import SR_PER_DEG2
from metcalfe.cosmology.core import Cosmology
from metcalfe.counts import config

LN10 = np.log(10.0)


def schechter_safe(lf, absolute_magnitude):
    """phi(M) per Mpc^3 per mag, without overflow for very bright M (returns 0 there)."""
    ln_x = 0.4 * LN10 * (lf.m_star - np.asarray(absolute_magnitude, dtype=float))
    ln_x = np.minimum(ln_x, 700.0)
    return 0.4 * LN10 * lf.phi_star * np.exp((lf.alpha + 1.0) * ln_x - np.exp(ln_x))


@dataclass
class BandModel:
    """Everything the integral needs for one band and one configuration."""

    band: str
    cosmology: Cosmology
    luminosity_functions: list
    redshifts: np.ndarray  # [K+E] grid redshifts
    corrections: np.ndarray  # (type, z) in mag; +inf where the galaxy has not formed
    b_minus_x: np.ndarray  # (type,) rest-frame colour, Vega
    z_formation: float
    ab_minus_vega: float = 0.0


class CountIntegral:
    def __init__(self, model: BandModel, n_z=config.N_Z, z_lower=config.Z_LOWER, z_upper=None):
        self.model = model
        z_upper = min(model.z_formation, model.redshifts[-1]) if z_upper is None else z_upper
        self.z = np.exp(np.linspace(np.log(z_lower), np.log(z_upper), n_z))
        self.ln_z_step = np.log(self.z[1] / self.z[0])
        self.distance_modulus = np.asarray(model.cosmology.distance_modulus(self.z))
        self.volume = np.asarray(model.cosmology.dvdz(self.z)) * SR_PER_DEG2 * self.z  # per ln z
        finite = np.where(np.isfinite(model.corrections), model.corrections, 1.0e3)
        self.corrections = np.array([np.interp(self.z, model.redshifts, row) for row in finite])

    def differential_vega(self, m_vega):
        """n(m) per mag per deg^2 at Vega magnitude(s) m."""
        m = np.atleast_1d(np.asarray(m_vega, dtype=float))
        out = np.zeros(m.shape)
        for i, lf in enumerate(self.model.luminosity_functions):
            m_b = (m[:, None] - self.distance_modulus[None, :] - self.corrections[i][None, :]
                   + self.model.b_minus_x[i])
            integrand = schechter_safe(lf, m_b) * self.volume[None, :]
            out += np.trapezoid(integrand, dx=self.ln_z_step, axis=1)
        return out

    def differential_ab(self, m_ab):
        return self.differential_vega(np.asarray(m_ab, dtype=float) - self.model.ab_minus_vega)

    def per_bin_ab(self, centres_ab, width=config.BIN_WIDTH, samples=config.BIN_SAMPLES):
        """Counts per bin per deg^2 (Simpson over the bin), AB magnitudes."""
        centres = np.atleast_1d(np.asarray(centres_ab, dtype=float))
        offsets = np.linspace(-width / 2, width / 2, samples)
        values = np.array([self.differential_ab(centre + offsets) for centre in centres])
        weights = np.ones(samples)
        weights[1:-1:2], weights[2:-1:2] = 4.0, 2.0
        return values @ weights * (width / (samples - 1)) / 3.0

    def redshift_distribution(self, m_vega):
        """dn/dz per deg^2 per mag at one magnitude, summed over types (for diagnostics)."""
        total = np.zeros(self.z.shape)
        for i, lf in enumerate(self.model.luminosity_functions):
            m_b = m_vega - self.distance_modulus - self.corrections[i] + self.model.b_minus_x[i]
            total += schechter_safe(lf, m_b) * self.volume / self.z
        return self.z, total
