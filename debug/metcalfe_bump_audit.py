"""Audit of the bump in the Stage 2 evolving counts: code defects or deviations from the paper?

Part A tests the code against independent references. Part B switches each known deviation
from Metcalfe et al. (2001) and measures the bump. Light: about 20 s.

    python -m debug.metcalfe_bump_audit

Bump measure: the steepest slope d log N / dm in 18 < m < 26 minus the slope at m = 19
(no-evolution models give about -0.1; a bump gives a large positive value).
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
from astropy.cosmology import LambdaCDM

from metcalfe.counts.integral import BandModel, CountIntegral
from metcalfe.counts.model import build_config_model, load_inputs
from metcalfe.stella_population.component_c.config import GALAXY_TYPES
from metcalfe.stella_population.component_c.spectrum import galaxy_spectrum
from metcalfe.stella_population.ised import read_ised
from metcalfe.stella_population.data_paths import default_bc95_paths
from metcalfe.stella_population.photometry import band_flux
from metcalfe.stella_population.sfr import exponential_sfr_spectrum
from paths import RESULT_DIR

M_FINE = np.arange(16.0, 27.01, 0.25)


# Madau (1995) mean intergalactic transmission ----------------------------------------------
LYMAN_LINES = ((1215.67, 3.6e-3), (1025.72, 1.7e-3), (972.537, 1.2e-3), (949.743, 9.3e-4))
LYMAN_LIMIT = 911.75


def madau_transmission(observed_aa, z):
    lam = np.asarray(observed_aa, dtype=float)
    tau = np.zeros_like(lam)
    for line, coefficient in LYMAN_LINES:
        inside = lam < line * (1.0 + z)
        tau[inside] += coefficient * (lam[inside] / line) ** 3.46
    x_c = lam / LYMAN_LIMIT
    x_em = 1.0 + z
    inside = x_c < x_em
    xc = x_c[inside]
    tau[inside] += (
        0.25 * xc**3 * (x_em**0.46 - xc**0.46)
        + 9.4 * xc**1.5 * (x_em**0.18 - xc**0.18)
        - 0.7 * xc**3 * (xc**-1.32 - x_em**-1.32)
        - 0.023 * (x_em**1.68 - xc**1.68)
    )
    return np.exp(-np.clip(tau, 0.0, 700.0))


# Alternative [K+E] grid with switches --------------------------------------------------------
def ke_rows(ssp, cosmology, t_gal, tau, galaxy_type, band, redshifts, igm=False, with_dust=True):
    wavelengths = ssp.wavelengths_aa
    today = galaxy_spectrum(ssp, galaxy_type, tau, t_gal, with_dust)
    reference = band_flux(wavelengths, today, band, 0.0)
    out = np.full(len(redshifts), np.inf)
    for k, z in enumerate(redshifts):
        age = t_gal - float(cosmology.lookback_time(z))
        if age < 0.01:
            continue
        young = galaxy_spectrum(ssp, galaxy_type, tau, age, with_dust)
        if igm and z > 0:
            young = young * madau_transmission(wavelengths * (1.0 + z), z)
        out[k] = -2.5 * np.log10(band_flux(wavelengths, young, band, z) / reference)
    return out


def counts_with(model, band, taus=None, igm=False, early_no_evolution=False):
    """Counts per 0.5 mag (AB) after replacing the [K+E] rows by the chosen variant."""
    inputs = load_inputs()
    base = model.band_model(band, "ke")
    z = base.redshifts
    corrections = base.corrections.copy()
    if taus is not None or igm:
        taus = taus or {}
        for i, galaxy_type in enumerate(GALAXY_TYPES):
            base_type = next(t for t in GALAXY_TYPES if t.name == galaxy_type.base_name)
            tau = taus.get(base_type.name, model.type_models[base_type.name].tau_gyr)
            corrections[i] = ke_rows(inputs.ssp, model.cosmology, model.t_gal_gyr, tau, base_type,
                                     inputs.passbands[band], z, igm=igm)
    if early_no_evolution:
        k_only = model.band_model(band, "k").corrections
        corrections[:2] = k_only[:2]
    return CountIntegral(replace(base, corrections=corrections)).per_bin_ab(M_FINE)


def bump(counts):
    slope = np.gradient(np.log10(counts), M_FINE)
    window = (M_FINE > 18) & (M_FINE < 26)
    return float(slope[window].max() - np.interp(19.0, M_FINE, slope)), float(M_FINE[window][np.argmax(slope[window])])


# Part A: code checks ---------------------------------------------------------------------------
def part_a(results):
    print("\nA1. Our exponential-SFR spectrum against BC95's own tau = 1 Gyr file, ultraviolet")
    paths = default_bc95_paths()
    inputs = load_inputs()
    ssp = inputs.ssp
    tau1 = read_ised(paths.tau1_ised, "bc95_tau1_sp_1")
    uv = (ssp.wavelengths_aa > 1300) & (ssp.wavelengths_aa < 3000)
    worst = 0.0
    for target in (0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
        index = int(np.argmin(np.abs(ssp.ages_gyr - target)))
        ours = exponential_sfr_spectrum(ssp, 1.0, ssp.ages_gyr[index])
        ratio = np.trapezoid(ours[uv], ssp.wavelengths_aa[uv]) / np.trapezoid(tau1.spectra[index, uv], ssp.wavelengths_aa[uv])
        worst = max(worst, abs(2.5 * np.log10(ratio)))
        print(f"  age {ssp.ages_gyr[index]:6.3f} Gyr: 1300-3000 A flux ours / BC95 = {ratio:.4f}")
    results["A1_worst_uv_mag"] = worst

    print("\nA2. Galaxy age t_gal - t_lb(z) against astropy (updated cosmology)")
    model = build_config_model("updated")
    astro = LambdaCDM(H0=67.4, Om0=0.315, Ode0=0.685, Tcmb0=0)
    diff = max(abs(float(model.cosmology.lookback_time(z)) - astro.lookback_time(z).value) for z in (1, 2, 3, 4, 6))
    print(f"  largest lookback difference z = 1 to 6: {diff:.2e} Gyr")
    results["A2_lookback_diff_gyr"] = diff

    print("\nA3. Stored [K+E] grid against an independent recomputation (E/S0, r)")
    j = model.grid.band_names.index("r")
    z = model.grid.redshifts
    redo = ke_rows(ssp, model.cosmology, model.t_gal_gyr, model.type_models["E/S0"].tau_gyr,
                   GALAXY_TYPES[0], inputs.passbands["r"], z)
    finite = np.isfinite(redo)
    diff = float(np.max(np.abs(redo[finite] - model.grid.k_plus_e[0, j][finite])))
    print(f"  largest difference: {diff:.2e} mag")
    results["A3_ke_diff_mag"] = diff

    print("\nA4. Physical size of the brightening: UV light per star formation rate")
    # Kennicutt (1998): L_nu(1500 A) = 8e27 erg/s/Hz per Msun/yr (Salpeter). E/S0 at z = 3.
    tau = model.type_models["E/S0"].tau_gyr
    age = model.t_gal_gyr - float(model.cosmology.lookback_time(3.0))
    sfr = np.exp(-age / tau) / (tau * 1e9)  # Msun/yr per Msun formed
    spectrum = galaxy_spectrum(ssp, GALAXY_TYPES[0], tau, age, True)
    w = ssp.wavelengths_aa
    near = (w > 1450) & (w < 1550)
    l_lambda = np.mean(spectrum[near]) * 3.826e33  # erg/s/A per Msun formed
    l_nu = l_lambda * 1500.0**2 / 2.998e18
    print(f"  age {age:.2f} Gyr, SFR {sfr:.3g} /yr per Msun formed: model L_nu(1500) / Kennicutt = {l_nu / (8e27 * sfr):.2f}")
    results["A4_uv_over_kennicutt"] = float(l_nu / (8e27 * sfr))
    return model


# Part B: deviations ---------------------------------------------------------------------------
def part_b(results):
    print("\nB. Bump size (steepest slope minus slope at 19) and where it peaks, per variant")
    rows = []
    for key in ("legacy", "updated"):
        model = build_config_model(key)
        for band in ("u", "g", "r", "i"):
            variants = {
                "as built": model.integral(band).per_bin_ab(M_FINE),
                "no evolution": model.integral(band, "k").per_bin_ab(M_FINE),
                "+ Madau IGM": counts_with(model, band, igm=True),
                "paper tau (E/S0, Sab 2.5; spirals 9)": counts_with(model, band, taus={"E/S0": 2.5, "Sbc": 9.0}),
                "paper tau + Madau": counts_with(model, band, taus={"E/S0": 2.5, "Sbc": 9.0}, igm=True),
                "early types not evolving": counts_with(model, band, early_no_evolution=True),
            }
            for name, counts in variants.items():
                size, where = bump(counts)
                n22 = float(np.log10(np.interp(22.25, M_FINE, counts)))
                rows.append(dict(config=key, band=band, variant=name, bump=size, peak_m=where, log_n_22=n22))
                print(f"  {key:<8} {band}  {name:<38} bump {size:+.2f} at m = {where:5.2f}   log N(22.25) = {n22:.2f}")
    results["B"] = rows


def main():
    results = {}
    part_a(results)
    part_b(results)
    out = RESULT_DIR / "metcalfe" / "bump_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
