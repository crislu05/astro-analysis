"""Load BC95 inputs used by the figure suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from metcalfe.stella_population.component_c.config import (
    GALAXY_TYPES,
    PHOTON_COUNTING,
)
from metcalfe.stella_population.data_paths import BC95Paths, default_bc95_paths
from metcalfe.stella_population.filters import read_filterbin
from metcalfe.stella_population.ised import read_ised
from metcalfe.stella_population.photometry import Filter, band_flux, read_vega_spectrum, vega_colour
from metcalfe.figures.config import UV_CENTRE_AA, UV_WIDTH_AA


def find_paths(bc95_dir: Path | str | None = None) -> BC95Paths:
    if bc95_dir is None:
        return default_bc95_paths()
    directory = Path(bc95_dir)

    def first(*names: str) -> Path:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        return directory / names[0]

    return BC95Paths(
        ssp_ised=first("bc95_ssp_sp_1.ised"),
        tau1_ised=first("bc95_tau1_sp_1.ised"),
        vega_spectrum=first("alpha_lyrae_kurucz.txt", "vega_kurucz.txt", "alpha_lyrae.txt"),
        ssp_3color=first("bc95_ssp_sp_1.3color"),
        ssp_1color=first("bc95_ssp_sp_1.1color"),
        filterbin=first("FILTERBIN.RES"),
    )


class Bc95FigureData:
    def __init__(self, paths: BC95Paths):
        for label, path in (
            ("SSP .ised", paths.ssp_ised),
            ("FILTERBIN.RES", paths.filterbin),
            ("Vega spectrum", paths.vega_spectrum),
        ):
            if not Path(path).is_file():
                raise FileNotFoundError(f"{label} not found: {path}")
        self.ssp = read_ised(paths.ssp_ised, "bc95_ssp_sp_1")
        self.filters = read_filterbin(paths.filterbin)
        self.vega = read_vega_spectrum(paths.vega_spectrum)
        self.tau1 = (
            read_ised(paths.tau1_ised, "bc95_tau1_sp_1") if Path(paths.tau1_ised).is_file() else None
        )
        self.wavelengths = self.ssp.wavelengths_aa
        self.ages_yr = self.ssp.ages_yr

    def band(self, filter_id: int):
        return self.filters.filter(filter_id)

    def nearest_age_index(self, age_yr: float) -> int:
        return int(np.argmin(np.abs(self.ages_yr - age_yr)))


def uv_band() -> Filter:
    wavelengths = np.linspace(UV_CENTRE_AA - UV_WIDTH_AA / 2, UV_CENTRE_AA + UV_WIDTH_AA / 2, 200)
    return Filter("UV1500", wavelengths, np.ones_like(wavelengths))


def band_flux_value(wavelengths, spectrum, band, redshift=0.0):
    return band_flux(wavelengths, spectrum, band, redshift, PHOTON_COUNTING)


def vega_colour_value(data: Bc95FigureData, spectrum, band_one, band_two):
    return vega_colour(
        data.wavelengths, spectrum, band_one, band_two, data.vega, 0.0, PHOTON_COUNTING
    )


def galaxy_type_by_name(name: str):
    return next(t for t in GALAXY_TYPES if t.name == name)