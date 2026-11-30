"""Audit of the model against Metcalfe et al. (2001): which settings reproduce the published curves.

Variants of the legacy (q0 = 0.05) model are compared with the curves extracted from the paper's
figures 10 to 13 (data/metcalfe2001/model_counts_fig10_13.json), ours minus paper in dex at
m = 18, 20, 22, 24, 26 (Vega). Light: about a minute.
    python -m debug.metcalfe_paper_audit
"""

import json
from dataclasses import replace

import numpy as np
from astropy.cosmology import LambdaCDM

from metcalfe.counts.integral import CountIntegral
from metcalfe.counts.model import build_config_model, load_inputs
from metcalfe.stella_population.component_c.config import BASE_TYPES, GALAXY_TYPES
from metcalfe.stella_population.component_c.ke_grid import expand_to_all_types, k_plus_e_grid
from paths import REPO_DATA_DIR

MAGS = np.array([18.0, 20.0, 22.0, 24.0, 26.0])
PAPER_TAU = {"E/S0": 2.5, "Sbc": 9.0}


def x3_reweighted(ssp):
    turnoff = np.clip((np.maximum(ssp.ages_gyr, 1e-6) / 10.0) ** (-1 / 2.5), 0.08, 125.0)
    return replace(ssp, spectra=ssp.spectra * (turnoff**-1.65)[:, None])


def grid(inputs, model, ssp, taus, band, dust):
    g = k_plus_e_grid(ssp, model.cosmology, model.t_gal_gyr, taus, [(band, inputs.passbands[band])], BASE_TYPES, with_dust=dust)
    g = expand_to_all_types(g, GALAXY_TYPES)
    ke = np.where(np.isfinite(g.k_plus_e[:, 0, :]), g.k_plus_e[:, 0, :], np.inf)
    k = np.where(np.isfinite(g.k_plus_e[:, 0, :]), g.k_only[:, 0, :], np.inf)
    return ke, k


def main():
    inputs = load_inputs()
    model = build_config_model("legacy", inputs)
    paper = json.loads((REPO_DATA_DIR / "metcalfe2001" / "model_counts_fig10_13.json").read_text())["bands"]

    astro = LambdaCDM(H0=50, Om0=0.1, Ode0=0.0, Tcmb0=0)
    z = np.array([0.1, 0.5, 1, 2, 4, 6])
    print("Cosmology (legacy) against astropy: DM", np.max(np.abs(np.asarray(model.cosmology.distance_modulus(z)) - astro.distmod(z).value)),
          "dV/dz", np.max(np.abs(np.asarray(model.cosmology.dvdz(z)) / astro.differential_comoving_volume(z).value - 1)))
    print(f"t_lb(6.3) = {astro.lookback_time(6.3).value:.3f} Gyr: the paper's z_f = 6.3 is 16 Gyr rounded")

    fitted = {name: model.type_models[name].tau_gyr for name in PAPER_TAU}
    x3 = x3_reweighted(inputs.ssp)
    variants = {
        "no evolution, as built (fitted tau, dust)": ("k", inputs.ssp, fitted, True),
        "no evolution, paper tau, dust": ("k", inputs.ssp, PAPER_TAU, True),
        "no evolution, paper tau, no dust": ("k", inputs.ssp, PAPER_TAU, False),
        "evolving, as built (Salpeter, fitted tau, dust)": ("ke", inputs.ssp, fitted, True),
        "evolving, x=3 early types, paper tau, dust": ("ke", "x3", PAPER_TAU, True),
        "evolving, x=3 early types, paper tau, no dust": ("ke", "x3", PAPER_TAU, False),
    }
    label = {"k": "No evoln q0=0.05", "ke": "Evoln q0=0.05"}
    for name, (mode, ssp, taus, dust) in variants.items():
        print(f"\n{name}")
        for band in ("U", "B", "R", "I"):
            ke, k = grid(inputs, model, inputs.ssp, taus, band, dust)
            corr = ke if mode == "ke" else k
            if ssp == "x3":
                ke3, _ = grid(inputs, model, x3, taus, band, dust)
                corr = corr.copy()
                corr[:2] = ke3[:2]
            integral = CountIntegral(replace(model.band_model(band, mode), corrections=corr))
            curve = paper[band]["models"][label[mode]]
            diff = np.log10(integral.per_bin_ab(MAGS + model.ab_minus_vega[band])) - np.interp(MAGS, curve["m"], curve["log10N"])
            print(f"  {band}: " + " ".join(f"{d:+.3f}" for d in diff))


if __name__ == "__main__":
    main()
