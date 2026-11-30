"""Build the count model of one configuration in every band from the BC95 inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from metcalfe.cosmology.core import Cosmology
from metcalfe.counts import config
from metcalfe.counts.integral import BandModel, CountIntegral
from metcalfe.passbands import response
from metcalfe.passbands.model import RestColours, ke_grids, rest_colours
from metcalfe.stella_population.component_c.config import (
    B_CCD_COLOUR_TERM,
    MODEL_B_ID,
    MODEL_R_ID,
    PAPER_BAND_IDS,
    Bands,
)
from metcalfe.stella_population.component_c.tau import build_type_models
from metcalfe.stella_population.data_paths import default_bc95_paths
from metcalfe.stella_population.filters import read_filterbin
from metcalfe.stella_population.ised import read_ised
from metcalfe.stella_population.photometry import read_vega_spectrum


@dataclass
class Inputs:
    ssp: object
    bands: Bands  # the paper's b and r (Johnson B, Cousins R), Vega, b_ccd colour term
    passbands: dict  # band key -> Filter, paper and SWIRE bands
    ab_minus_vega: dict  # band key -> m_AB - m_Vega


@lru_cache(maxsize=1)
def load_inputs() -> Inputs:
    paths = default_bc95_paths()
    ssp = read_ised(paths.ssp_ised, "bc95_ssp_sp_1")
    library = read_filterbin(paths.filterbin)
    vega = read_vega_spectrum(paths.vega_spectrum)
    bands = Bands(library.filter(MODEL_B_ID), library.filter(MODEL_R_ID), vega, B_CCD_COLOUR_TERM)
    passbands = {key: library.filter(index) for key, index in PAPER_BAND_IDS.items()}
    passbands.update(response.load_all())
    offsets = {key: response.ab_minus_vega(band, vega) for key, band in passbands.items()}
    return Inputs(ssp, bands, passbands, offsets)


@dataclass
class ConfigModel:
    key: str
    cosmology: Cosmology
    t_gal_gyr: float
    z_formation: float
    type_models: dict
    colours: RestColours
    grid: object  # KEGrid over all types and bands
    luminosity_functions: list
    ab_minus_vega: dict
    integrals: dict = field(default_factory=dict)

    def band_model(self, band, evolution="ke") -> BandModel:
        j = self.grid.band_names.index(band)
        if evolution == "ke":
            corrections = self.grid.k_plus_e[:, j, :]
        elif evolution == "k":
            # no evolution: K of the present-day spectrum without dust (the paper's no-evolution models)
            k = self.grid.k_no_evolution if self.grid.k_no_evolution is not None else self.grid.k_only
            corrections = np.where(np.isfinite(self.grid.k_plus_e[:, j, :]), k[:, j, :], np.inf)
        elif evolution == "none":
            corrections = np.zeros_like(self.grid.k_only[:, j, :])
        else:
            raise ValueError(f"evolution must be one of {config.EVOLUTION_MODES}")
        functions = self.luminosity_functions
        if evolution != "ke":
            functions = [lf.scale_normalisation(config.NO_EVOLUTION_PHI_FACTOR) for lf in functions]
        return BandModel(
            band,
            self.cosmology,
            functions,
            self.grid.redshifts,
            corrections,
            self.colours.b_minus_x[:, self.colours.band_keys.index(band)],
            self.z_formation,
            self.ab_minus_vega[band],
        )

    def integral(self, band, evolution="ke") -> CountIntegral:
        key = (band, evolution)
        if key not in self.integrals:
            self.integrals[key] = CountIntegral(self.band_model(band, evolution))
        return self.integrals[key]


def build_config_model(key: str, inputs: Inputs | None = None, dz=config.KE_DZ) -> ConfigModel:
    inputs = inputs or load_inputs()
    count_config = config.COUNT_CONFIGS[key]
    cosmology = Cosmology(count_config.cosmology)
    t_gal = count_config.t_gal_gyr
    type_models, _ = build_type_models(inputs.ssp, inputs.bands, t_gal, fixed_tau=count_config.fixed_tau)
    colours = rest_colours(inputs.ssp, inputs.bands, t_gal, type_models, inputs.passbands)
    grid = ke_grids(inputs.ssp, cosmology, t_gal, type_models, inputs.passbands, dz=dz)
    return ConfigModel(
        key,
        cosmology,
        t_gal,
        float(cosmology.z_formation(t_gal)),
        type_models,
        colours,
        grid,
        count_config.luminosity_functions(),
        inputs.ab_minus_vega,
    )
