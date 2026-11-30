"""C6: [K + E] and evolution grids vs redshift."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from metcalfe.cosmology.core import Cosmology
from metcalfe.stella_population.component_c.config import (
    AGE_FLOOR_GYR,
    DUST_IN_KE_GRID,
    DUST_IN_NO_EVOLUTION,
    GALAXY_TYPES,
    IGM_ABSORPTION,
    KE_DZ,
    PHOTON_COUNTING,
)
from metcalfe.stella_population.component_c.spectrum import galaxy_spectrum
from metcalfe.stella_population.igm import rest_frame_transmission
from metcalfe.stella_population.photometry import Filter, band_flux


@dataclass
class KEGrid:
    config_name: str
    redshifts: np.ndarray
    band_names: list
    type_names: list
    k_plus_e: np.ndarray
    k_only: np.ndarray
    evolution: np.ndarray
    k_no_evolution: np.ndarray | None = None  # K for the no-evolution models (dust per DUST_IN_NO_EVOLUTION)


def k_plus_e_grid(
    ssp,
    cosmology: Cosmology,
    t_gal_gyr,
    taus,
    band_list,
    galaxy_types=GALAXY_TYPES,
    dz=KE_DZ,
    with_dust=DUST_IN_KE_GRID,
    igm=IGM_ABSORPTION,
    no_evolution_dust=DUST_IN_NO_EVOLUTION,
):
    """taus: dict type name -> tau [Gyr]; band_list: list of (name, Filter).

    igm: apply the Madau (1995) intergalactic transmission to the redshifted spectra (z > 0) for
    both [K+E] and K."""
    z_formation = cosmology.z_formation(t_gal_gyr)
    redshifts = np.arange(0.0, z_formation + 0.5 * dz, dz)
    redshifts = redshifts[redshifts <= z_formation]
    ages = t_gal_gyr - np.array([float(cosmology.lookback_time(z)) for z in redshifts])
    shape = (len(galaxy_types), len(band_list), len(redshifts))
    k_plus_e = np.full(shape, np.inf)
    k_only = np.full(shape, np.nan)
    k_no_evolution = np.full(shape, np.nan)
    wavelengths = ssp.wavelengths_aa

    for type_index, galaxy_type in enumerate(galaxy_types):
        tau = taus[galaxy_type.name]
        today = galaxy_spectrum(ssp, galaxy_type, tau, t_gal_gyr, with_dust)
        reference = [
            band_flux(wavelengths, today, band, 0.0, PHOTON_COUNTING) for _, band in band_list
        ]
        today_ne = galaxy_spectrum(ssp, galaxy_type, tau, t_gal_gyr, no_evolution_dust)
        reference_ne = [
            band_flux(wavelengths, today_ne, band, 0.0, PHOTON_COUNTING) for _, band in band_list
        ]
        for z_index, (z, age) in enumerate(zip(redshifts, ages)):
            if age < AGE_FLOOR_GYR:
                continue
            young = galaxy_spectrum(ssp, galaxy_type, tau, age, with_dust)
            shifted_today = today
            shifted_ne = today_ne
            if igm and z > 0:
                transmission = rest_frame_transmission(wavelengths, z)
                young = young * transmission
                shifted_today = today * transmission
                shifted_ne = today_ne * transmission
            for band_index, (_, band) in enumerate(band_list):
                flux_young = band_flux(wavelengths, young, band, z, PHOTON_COUNTING)
                flux_today_shifted = band_flux(wavelengths, shifted_today, band, z, PHOTON_COUNTING)
                k_plus_e[type_index, band_index, z_index] = -2.5 * np.log10(
                    flux_young / reference[band_index]
                )
                k_only[type_index, band_index, z_index] = -2.5 * np.log10(
                    flux_today_shifted / reference[band_index]
                )
                k_no_evolution[type_index, band_index, z_index] = -2.5 * np.log10(
                    band_flux(wavelengths, shifted_ne, band, z, PHOTON_COUNTING) / reference_ne[band_index]
                )

    return KEGrid(
        config_name="",
        redshifts=redshifts,
        band_names=[name for name, _ in band_list],
        type_names=[galaxy_type.name for galaxy_type in galaxy_types],
        k_plus_e=k_plus_e,
        k_only=k_only,
        evolution=k_plus_e - k_only,
        k_no_evolution=k_no_evolution,
    )

def expand_to_all_types(base_grid, galaxy_types=GALAXY_TYPES):
    """Grid over every type, each row copied from its base model's row.

    A colour-shifted type differs from its base model only by a constant per band, which
    cancels in every [K+E] ratio, so its row equals the base model's row."""
    index = {name: i for i, name in enumerate(base_grid.type_names)}
    rows = [index[t.base_name] for t in galaxy_types]
    return replace(
        base_grid,
        type_names=[t.name for t in galaxy_types],
        k_plus_e=base_grid.k_plus_e[rows],
        k_only=base_grid.k_only[rows],
        evolution=base_grid.evolution[rows],
        k_no_evolution=None if base_grid.k_no_evolution is None else base_grid.k_no_evolution[rows],
    )
