"""Build the count model of one sensitivity variant."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from metcalfe.cosmology.core import Cosmology
from metcalfe.counts import config as counts_config
from metcalfe.counts.integral import BandModel, CountIntegral
from metcalfe.counts.model import ConfigModel, load_inputs
from metcalfe.passbands.model import rest_colours
from metcalfe.sensitivity import config
from metcalfe.stella_population.component_c.config import GALAXY_TYPES
from metcalfe.stella_population.component_c.ke_grid import KEGrid, expand_to_all_types, k_plus_e_grid
from metcalfe.stella_population.component_c.tau import build_type_models


def turnoff_mass(age_gyr):
    age = np.maximum(np.asarray(age_gyr, dtype=float), 1.0e-6)
    mass = (age / config.TURNOFF_REFERENCE_GYR) ** (-1.0 / config.TURNOFF_EXPONENT)
    return np.clip(mass, *config.TURNOFF_LIMITS_MSUN)


def steep_imf_ssp(ssp, x=config.STEEP_X):
    """Approximate x = 3 SSP: weight each age by m_to^-(x - x_Salpeter)."""
    weight = turnoff_mass(ssp.ages_gyr) ** (-(x - config.SALPETER_X))
    return replace(ssp, spectra=ssp.spectra * weight[:, None])


def variant_types(variant):
    """Galaxy types with the variant's dust on the spirals."""
    if variant.a_b is None:
        return GALAXY_TYPES
    return tuple(replace(t, a_b=variant.a_b) if t.has_dust else t for t in GALAXY_TYPES)


def variant_type_models(inputs, count_config, base_models, variant, t_gal, galaxy_types):
    """tau per type: base values, except t_gal in a fitted configuration and the tau variants."""
    if variant.t_gal_gyr is not None and count_config.fixed_tau is None:
        models, _ = build_type_models(inputs.ssp, inputs.bands, t_gal, galaxy_types)
    elif variant.tau_fitted:
        models, _ = build_type_models(inputs.ssp, inputs.bands, t_gal, galaxy_types)
    else:
        models = dict(base_models)
    if variant.tau_scale != 1.0:
        models = {k: replace(m, tau_gyr=m.tau_gyr * variant.tau_scale) for k, m in models.items()}
    return models


def merge_grids(grids):
    """Stack single-type base grids (same redshifts and bands) into one grid."""
    first = grids[0]
    stack = lambda name: np.concatenate([getattr(g, name) for g in grids])
    return KEGrid(
        config_name="",
        redshifts=first.redshifts,
        band_names=first.band_names,
        type_names=[name for g in grids for name in g.type_names],
        k_plus_e=stack("k_plus_e"),
        k_only=stack("k_only"),
        evolution=stack("evolution"),
        k_no_evolution=stack("k_no_evolution"),
    )


def build_variant(config_key, variant, base_model=None, inputs=None, dz=counts_config.KE_DZ):
    """ConfigModel for one variant of a count configuration."""
    inputs = inputs or load_inputs()
    count_config = counts_config.COUNT_CONFIGS[config_key]
    cosmology = Cosmology(count_config.cosmology)
    t_gal = variant.t_gal_gyr or count_config.t_gal_gyr
    galaxy_types = variant_types(variant)
    if base_model is None:
        base_models, _ = build_type_models(inputs.ssp, inputs.bands, count_config.t_gal_gyr,
                                           fixed_tau=count_config.fixed_tau)
    else:
        base_models = base_model.type_models
    type_models = variant_type_models(inputs, count_config, base_models, variant, t_gal, galaxy_types)

    early_ssp = steep_imf_ssp(inputs.ssp) if variant.imf_early == "x3" else inputs.ssp
    ssp_for = {"E/S0": early_ssp, "Sbc": inputs.ssp}  # Sab follows E/S0; Scd, Sdm follow Sbc
    bases = [t for t in galaxy_types if t.is_base]
    swire = [(band, inputs.passbands[band]) for band in config.BANDS]
    grids = [
        k_plus_e_grid(ssp_for[t.name], cosmology, t_gal, {t.name: type_models[t.name].tau_gyr},
                      swire, (t,), dz=dz, igm=variant.igm)
        for t in bases
    ]
    grid = expand_to_all_types(merge_grids(grids), galaxy_types)

    # Rest-frame colours: corrected to Table 13 at z = 0, from each type's own spectrum
    colour_parts = {
        name: rest_colours(ssp, inputs.bands, t_gal, type_models, inputs.passbands,
                           tuple(t for t in galaxy_types if t.base_name == name))
        for name, ssp in ssp_for.items()
    }
    order = [t.name for t in galaxy_types]
    rows = {}
    for part in colour_parts.values():
        for i, name in enumerate(part.type_names):
            rows[name] = (part.b_minus_x[i], part.delta[i], part.paper_colours_model[i])
    colours = replace(
        colour_parts["E/S0"],
        type_names=order,
        b_minus_x=np.array([rows[name][0] for name in order]),
        delta=np.array([rows[name][1] for name in order]),
        paper_colours_model=np.array([rows[name][2] for name in order]),
    )

    z_formation = float(cosmology.z_formation(t_gal))
    if variant.z_cut is not None:
        z_formation = min(z_formation, variant.z_cut)
    model = ConfigModel(f"{config_key}:{variant.key}", cosmology, t_gal, z_formation, type_models,
                        colours, grid, count_config.luminosity_functions(), inputs.ab_minus_vega)
    return model


def counts(model, band, evolution, magnitudes_ab=config.MAGNITUDES_AB):
    """Counts per 0.5 mag per deg^2 at AB bin centres."""
    return model.integral(band, evolution).per_bin_ab(np.asarray(magnitudes_ab, dtype=float))
