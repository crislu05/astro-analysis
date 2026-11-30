"""Tables and output files of the Stage 2 count model."""

from __future__ import annotations

import json

import numpy as np

from metcalfe.counts import config
from metcalfe.counts.model import ConfigModel

BANDS_OUT = config.PAPER_BANDS + config.SWIRE_BANDS


def count_table(model: ConfigModel, centres=config.MAG_GRID_AB):
    """log10 counts per 0.5 mag per deg^2 at AB bin centres, evolving and not evolving."""
    rows = {}
    for band in BANDS_OUT:
        rows[band] = {
            mode: model.integral(band, mode).per_bin_ab(centres).tolist() for mode in ("ke", "k")
        }
    return {"centres_ab": list(map(float, centres)), "units": "galaxies per 0.5 mag per deg^2, AB", "bands": rows}


def print_summary(model: ConfigModel):
    print(f"\n{model.key}: {model.cosmology.params.name}, t_gal = {model.t_gal_gyr} Gyr, z_f = {model.z_formation:.2f}")
    print("  base tau [Gyr]: " + ", ".join(f"{n} {m.tau_gyr:.2f}" for n, m in model.type_models.items() if m.base_name == n))
    print("  m_AB - m_Vega: " + ", ".join(f"{k} {v:+.3f}" for k, v in model.ab_minus_vega.items()))
    keys = model.colours.band_keys
    print(f"  rest-frame (b_ccd - X)_0, Vega:  {'type':<5}" + "".join(f"{k:>7}" for k in keys))
    for i, name in enumerate(model.colours.type_names):
        print(f"  {'':<28}{name:<5}" + "".join(f"{v:>7.2f}" for v in model.colours.b_minus_x[i]))
    show = (16.25, 18.25, 20.25, 22.25, 24.25, 26.25)
    print("  log10 N per 0.5 mag per deg^2 (AB bin centres), evolving / no evolution")
    print(f"  {'band':<5}" + "".join(f"{m:>13.2f}" for m in show))
    for band in BANDS_OUT:
        evo = model.integral(band, "ke").per_bin_ab(show)
        flat = model.integral(band, "k").per_bin_ab(show)
        print(f"  {band:<5}" + "".join(f"{np.log10(a):>7.2f}/{np.log10(b):<5.2f}" for a, b in zip(evo, flat)))


def write_outputs(model: ConfigModel, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "config": model.key,
        "cosmology": model.cosmology.params.name,
        "t_gal_gyr": model.t_gal_gyr,
        "z_formation": model.z_formation,
        "tau_gyr": {n: m.tau_gyr for n, m in model.type_models.items()},
        "ab_minus_vega": model.ab_minus_vega,
        "rest_colours_vega": {
            "bands": model.colours.band_keys,
            "types": model.colours.type_names,
            "b_minus_x": model.colours.b_minus_x.tolist(),
            "colour_correction_knots_aa": model.colours.knots_aa.tolist(),
            "colour_correction_delta_mag": model.colours.delta.tolist(),
        },
        "counts": count_table(model),
    }
    path = out_dir / f"counts_model_{model.key}.json"
    path.write_text(json.dumps(data, indent=1))
    np.savez(
        out_dir / f"counts_kegrid_{model.key}.npz",
        redshifts=model.grid.redshifts,
        bands=np.array(model.grid.band_names),
        types=np.array(model.grid.type_names),
        k_plus_e=model.grid.k_plus_e,
        k_only=model.grid.k_only,
    )
    return path
