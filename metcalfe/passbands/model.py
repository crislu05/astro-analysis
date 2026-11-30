"""Rest-frame colours and [K+E] grids of the five types in any set of bands.

Colours: each type's present-day spectrum is its [K+E] spectrum (base-model tau, the grid's dust
setting) multiplied by a smooth correction 10^(-0.4 delta(lambda)), with delta piecewise linear in
ln(lambda) through knots at the pivot wavelengths of the paper's U, B, R and I bands (delta = 0 at
B, constant beyond the end knots). The three knot values are solved so that the spectrum has the
paper's Table 13 colours (u - b)_ccd, (b - r)_ccd and (r - i)_ccd exactly. Colours in any other
band (g', r', i' of SWIRE) follow from the corrected spectrum. The correction is applied at z = 0
only: [K+E] stays the base model's, as in the paper's construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metcalfe.cosmology.core import Cosmology
from metcalfe.passbands.response import lambda_pivot
from metcalfe.stella_population.component_c.config import (
    BASE_TYPES,
    DUST_IN_KE_GRID,
    GALAXY_TYPES,
    Bands,
)
from metcalfe.stella_population.component_c.ke_grid import expand_to_all_types, k_plus_e_grid
from metcalfe.stella_population.component_c.spectrum import galaxy_spectrum
from metcalfe.stella_population.photometry import Filter, vega_colour

ANCHOR_BANDS = ("U", "B", "R", "I")
MAX_ITERATIONS = 100
COLOUR_TOLERANCE = 1e-7


@dataclass
class RestColours:
    t_gal_gyr: float
    band_keys: list
    type_names: list
    b_minus_x: np.ndarray  # (type, band): (b_ccd - X), Vega, rest frame at t_gal
    knots_aa: np.ndarray  # pivot wavelengths of U, B, R, I
    delta: np.ndarray  # (type, 4): correction [mag] at the knots (B = 0)
    paper_colours_model: np.ndarray  # (type, 3): (u-b, b-r, r-i)_ccd of the corrected spectrum


def correction(wavelengths_aa, knots_aa, delta):
    return 10.0 ** (-0.4 * np.interp(np.log(wavelengths_aa), np.log(knots_aa), delta))


def ccd_colours(wavelengths, spectrum, anchors, vega, colour_term):
    """(u - b, b - r, r - i) in the paper's ccd system, b_ccd = B - colour_term (B - R)."""
    u_b = vega_colour(wavelengths, spectrum, anchors["U"], anchors["B"], vega)
    b_r = vega_colour(wavelengths, spectrum, anchors["B"], anchors["R"], vega)
    r_i = vega_colour(wavelengths, spectrum, anchors["R"], anchors["I"], vega)
    return np.array([u_b + colour_term * b_r, (1.0 - colour_term) * b_r, r_i])


def solve_correction(wavelengths, spectrum, anchors, vega, colour_term, targets, knots):
    """Knot values (U, B = 0, R, I) giving the target ccd colours; fixed-point iteration."""
    delta = np.zeros(4)
    residual = None
    for _ in range(MAX_ITERATIONS):
        model = ccd_colours(wavelengths, spectrum * correction(wavelengths, knots, delta), anchors, vega, colour_term)
        residual = model - targets
        if np.max(np.abs(residual)) < COLOUR_TOLERANCE:
            return delta, model
        step_r = residual[1] / (1.0 - colour_term)
        delta[0] -= residual[0]  # U fainter raises u - b
        delta[2] += step_r  # R fainter lowers b - r
        delta[3] += residual[2] + step_r  # I fainter lowers r - i; follow the change in R
    raise RuntimeError(f"colour correction did not converge: residual {residual}")


def rest_colours(ssp, bands: Bands, t_gal_gyr, type_models, passbands: dict[str, Filter],
                 galaxy_types=GALAXY_TYPES, with_dust=DUST_IN_KE_GRID) -> RestColours:
    """(b_ccd - X)_0 for every type and band; type_models from build_type_models (Stage 1)."""
    missing = [key for key in ANCHOR_BANDS if key not in passbands]
    if missing:
        raise KeyError(f"passbands must include the paper's bands {ANCHOR_BANDS}; missing {missing}")
    anchors = {key: passbands[key] for key in ANCHOR_BANDS}
    knots = np.array([lambda_pivot(anchors[key]) for key in ANCHOR_BANDS])
    keys = list(passbands)
    wavelengths = ssp.wavelengths_aa
    colours = np.zeros((len(galaxy_types), len(keys)))
    deltas = np.zeros((len(galaxy_types), 4))
    achieved = np.zeros((len(galaxy_types), 3))
    for i, galaxy_type in enumerate(galaxy_types):
        model = type_models[galaxy_type.name]
        spectrum = galaxy_spectrum(ssp, galaxy_type, model.tau_gyr, t_gal_gyr, with_dust)
        targets = np.array([galaxy_type.target_ub, galaxy_type.target_br, galaxy_type.target_ri])
        deltas[i], achieved[i] = solve_correction(
            wavelengths, spectrum, anchors, bands.vega, bands.colour_term, targets, knots
        )
        corrected = spectrum * correction(wavelengths, knots, deltas[i])
        b_minus_r = vega_colour(wavelengths, corrected, anchors["B"], anchors["R"], bands.vega)
        for j, key in enumerate(keys):
            b_minus_x = vega_colour(wavelengths, corrected, anchors["B"], passbands[key], bands.vega)
            colours[i, j] = b_minus_x - bands.colour_term * b_minus_r
    return RestColours(t_gal_gyr, keys, [t.name for t in galaxy_types], colours, knots, deltas, achieved)


def ke_grids(ssp, cosmology: Cosmology, t_gal_gyr, type_models, passbands: dict[str, Filter],
             dz=None, galaxy_types=GALAXY_TYPES):
    """[K+E] for the base models in every band, expanded to all types."""
    taus = {t.name: type_models[t.name].tau_gyr for t in BASE_TYPES}
    kwargs = {} if dz is None else {"dz": dz}
    base = k_plus_e_grid(ssp, cosmology, t_gal_gyr, taus, list(passbands.items()), BASE_TYPES, **kwargs)
    return expand_to_all_types(base, galaxy_types)
