"""Count model configurations, bands and numerical settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from metcalfe.cosmology.config import LEGACY_Q005, UPDATED, UPDATED_TGAL_12P5, CosmologyParams
from metcalfe.luminosity.presets import LEGACY_TYPES, updated_types
from metcalfe.stella_population.component_c.config import PAPER_TAU_GYR


@dataclass(frozen=True)
class CountConfig:
    key: str
    cosmology: CosmologyParams
    t_gal_gyr: float
    luminosity_functions: Callable[[], list]
    fixed_tau: dict | None = None  # the paper's tau for the legacy model; None: fit to Table 13 b - r


COUNT_CONFIGS = {
    "legacy": CountConfig("legacy", LEGACY_Q005, 16.0, lambda: list(LEGACY_TYPES), PAPER_TAU_GYR),
    "updated": CountConfig("updated", UPDATED, 13.0, updated_types),
    "updated_tgal_12p5": CountConfig("updated_tgal_12p5", UPDATED_TGAL_12P5, 12.5, updated_types),
}

# Bands: the paper's ccd bands (Vega; BC95 Buser U, Buser B3, Cousins R and I) and the SWIRE bands.
PAPER_BANDS = ("U", "B", "R", "I")
SWIRE_BANDS = ("u", "g", "r", "i")

# Metcalfe et al. (2001), Table 13: "phi*s are given for our evolving models; 10% higher phi*s are
# used for the no-evolution models."
NO_EVOLUTION_PHI_FACTOR = 1.1

# Evolution modes: "ke" = [K+E] (evolving), "k" = K only (no evolution), "none" = no correction.
EVOLUTION_MODES = ("ke", "k", "none")

# Numerics
Z_LOWER = 1.0e-4  # below this the volume is negligible at every magnitude used
N_Z = 4000  # points in ln z for the trapezoid integral
KE_DZ = 0.02  # [K+E] grid spacing (Component C default)
BIN_WIDTH = 0.5  # data are per 0.5 mag per deg^2
MAG_GRID_AB = np.arange(12.25, 28.0, 0.5)  # bin centres for tables
BIN_SAMPLES = 5  # Simpson samples per bin
