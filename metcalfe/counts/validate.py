"""Stage 2 checks: passbands, AB offsets, K(z) for power laws, colours, grids, the count integral."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from metcalfe.cosmology.config import SR_PER_DEG2
from metcalfe.counts import config
from metcalfe.counts.integral import CountIntegral, schechter_safe
from metcalfe.counts.model import build_config_model, load_inputs
from metcalfe.luminosity.counts import non_evolving_counts_per_deg2
from metcalfe.passbands import config as pb_config
from metcalfe.passbands import response
from metcalfe.stella_population.component_c.config import GALAXY_TYPES
from metcalfe.stella_population.photometry import band_flux
from metcalfe.stella_population.report import Report

POWER_LAW_SLOPES = (-2.0, 0.0, 1.0)  # f_lambda ~ lambda^beta; beta = -2 is flat f_nu
POWER_LAW_REDSHIFTS = (0.5, 1.0, 2.0, 3.0)
PAPER_COMPARE_MAGS = np.arange(16.0, 26.01, 1.0)
# No-evolution reproduction test: all four bands to m = 26 (paper tau, no dust without evolution).
PAPER_REPRODUCTION_FAINT_LIMIT = {"U": 26.0, "B": 26.0, "R": 26.0, "I": 26.0}
PAPER_REPRODUCTION_TOLERANCE_DEX = 0.03


def check_passbands(report, inputs):
    print("\nP1. SWIRE passbands against the SVO properties and the mosaic headers")
    for band in pb_config.SWIRE_PASSBANDS:
        curve = inputs.passbands[band.key]
        report.check(f"{band.label} ({band.kpno_id}) lambda_mean", response.lambda_mean(curve),
                     band.svo_lambda_mean_aa, pb_config.LAMBDA_MEAN_TOLERANCE_AA, " A")
        report.check(f"{band.label} W_eff", response.width_eff(curve), band.svo_width_eff_aa,
                     pb_config.WIDTH_TOLERANCE_AA, " A")
        report.check_true(f"{band.label}: KPNO id {band.kpno_id[-4:]} is in header FILTER '{band.header_filter}'",
                          band.kpno_id[-4:] in band.header_filter)


def check_ab_offsets(report, inputs):
    print("\nP2. AB minus Vega offsets (our Vega spectrum, scaled to 5556 A) against SVO")
    for band in pb_config.SWIRE_PASSBANDS:
        report.check(f"{band.label}: m_AB - m_Vega", inputs.ab_minus_vega[band.key],
                     response.svo_ab_minus_vega(band), pb_config.AB_OFFSET_TOLERANCE_MAG, " mag")
    for key in config.PAPER_BANDS:
        print(f"  [INFO] {key}: m_AB - m_Vega = {inputs.ab_minus_vega[key]:+.3f} mag")


def check_power_law_k(report, inputs):
    print("\nP3. K(z) for power-law spectra: K = 2.5 (beta + 1) log10(1 + z) exactly")
    wavelengths = np.geomspace(50.0, 1.0e5, 20000)
    worst = 0.0
    for key, band in inputs.passbands.items():
        for beta in POWER_LAW_SLOPES:
            spectrum = wavelengths**beta
            today = band_flux(wavelengths, spectrum, band, 0.0)
            for z in POWER_LAW_REDSHIFTS:
                k = -2.5 * np.log10(band_flux(wavelengths, spectrum, band, z) / today)
                worst = max(worst, abs(k - 2.5 * (beta + 1.0) * np.log10(1.0 + z)))
    report.check("largest |K - analytic| over 6 bands, 3 slopes, 4 redshifts", worst, 0.0, 2e-3, " mag")


def check_colours(report, model):
    print(f"\nP4. Rest-frame colours, {model.key} (t_gal = {model.t_gal_gyr} Gyr)")
    colours = model.colours
    targets = np.array([[t.target_ub, t.target_br, t.target_ri] for t in GALAXY_TYPES])
    report.check(
        "every type reproduces its Table 13 (u-b, b-r, r-i)_ccd: largest error",
        float(np.max(np.abs(colours.paper_colours_model - targets))), 0.0, 1e-5, " mag",
    )
    report.check_true(
        "the B knot is fixed (delta_B = 0) and every correction is below 1 mag",
        np.all(colours.delta[:, 1] == 0.0) and np.all(np.abs(colours.delta) < 1.0),
    )
    keys = colours.band_keys
    b_minus_r = colours.b_minus_x[:, keys.index("R")]
    report.check_true(
        "(b_ccd - B) = -0.012 (B - R) for every type (colour term)",
        np.allclose(colours.b_minus_x[:, keys.index("B")], -0.012 * b_minus_r / (1 - 0.012), atol=1e-9),
    )
    print("  [INFO] correction at the U, R, I knots [mag]: " + "; ".join(
        f"{n} {d[0]:+.2f} {d[2]:+.2f} {d[3]:+.2f}" for n, d in zip(colours.type_names, colours.delta)))
    for key in ("g", "r", "i"):
        report.check_true(
            f"(b - {key}) gets redder from Sdm to E/S0",
            np.all(np.diff(colours.b_minus_x[::-1, keys.index(key)]) > 0),
        )
    offsets = model.ab_minus_vega
    print("  [INFO] AB colours at z = 0 (SDSS-like system)")
    print(f"  {'type':<5} {'u-g':>6} {'g-r':>6} {'r-i':>6} {'R-r':>7}"),
    for i, name in enumerate(colours.type_names):
        bx = dict(zip(keys, colours.b_minus_x[i]))
        u_g = bx["g"] - bx["u"] + offsets["u"] - offsets["g"]
        g_r = bx["r"] - bx["g"] + offsets["g"] - offsets["r"]
        r_i = bx["i"] - bx["r"] + offsets["r"] - offsets["i"]
        print(f"  {name:<5} {u_g:>6.2f} {g_r:>6.2f} {r_i:>6.2f} {bx['r'] - bx['R']:>7.2f}")


def check_grids(report, model):
    print(f"\nP5. [K+E] grids in every band, {model.key}")
    grid = model.grid
    report.check_true("[K+E] = K = 0 at z = 0 in every band and type",
                      np.allclose(grid.k_plus_e[:, :, 0], 0.0, atol=1e-9) and np.allclose(grid.k_only[:, :, 0], 0.0, atol=1e-9))
    finite = np.isfinite(grid.k_plus_e)
    worst = 0.0
    for i in range(grid.k_plus_e.shape[0]):
        for j in range(grid.k_plus_e.shape[1]):
            values = grid.k_plus_e[i, j][finite[i, j]]
            z = grid.redshifts[finite[i, j]]
            inner = values[z <= 4.0]
            if len(inner) > 2:
                worst = max(worst, float(np.max(np.abs(np.diff(inner, 2)))))
    report.check("smoothness: largest second difference of [K+E] (z < 4)", worst, 0.0, 0.05, " mag")
    report.check_true("derived types share their base model's rows",
                      np.array_equal(grid.k_plus_e[1], grid.k_plus_e[0]) and np.array_equal(grid.k_plus_e[3], grid.k_plus_e[2]))
    report.check("grid ends at z_f (within one step)", grid.redshifts[-1], model.z_formation, config.KE_DZ, "")


def check_integral(report, model):
    print(f"\nP6. Count integral, {model.key}")
    # (a) no corrections, no colours, z to 15: equals Component B's non-evolving integral
    band_model = model.band_model("B", "none")
    band_model.b_minus_x = np.zeros_like(band_model.b_minus_x)
    flat = CountIntegral(band_model, z_upper=14.9, n_z=8000)
    for m in (16.0, 20.0, 24.0):
        ours = float(flat.differential_vega(m)[0])
        reference = non_evolving_counts_per_deg2(model.cosmology, model.luminosity_functions, m, m_faint=-5.0, z_high=14.9)
        report.check(f"no corrections, m = {m:g}: ours / (1.1 x Component B)", ours / (config.NO_EVOLUTION_PHI_FACTOR * reference), 1.0, 5e-3)
    # (b) trapezoid against adaptive quadrature, evolving r band
    integral = model.integral("r")
    bm = integral.model
    for m in (18.0, 23.0):
        def integrand(ln_z):
            z = np.exp(ln_z)
            total = 0.0
            for i, lf in enumerate(bm.luminosity_functions):
                corr = np.interp(z, bm.redshifts, np.where(np.isfinite(bm.corrections[i]), bm.corrections[i], 1e3))
                total += float(schechter_safe(lf, m - float(bm.cosmology.distance_modulus(z)) - corr + bm.b_minus_x[i]))
            return total * float(bm.cosmology.dvdz(z)) * z
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IntegrationWarning)
            exact, _ = quad(integrand, np.log(config.Z_LOWER), np.log(integral.z[-1]), limit=400, epsrel=1e-7)
        report.check(f"r, m_Vega = {m:g}: trapezoid / quad", float(integral.differential_vega(m)[0]) / (exact * SR_PER_DEG2), 1.0, 2e-3)
    # (c) Euclidean slope at the bright end and (d) evolution negligible there
    for band in ("B", "r"):
        evolving = model.integral(band)
        n13, n14 = evolving.differential_vega([13.0, 14.0])
        report.check(f"{band}: bright-end slope d log n / dm (13 to 14)", np.log10(n14 / n13), 0.6, 0.03)
        no_evolution = model.integral(band, "k").differential_vega([12.0, 14.0]) / config.NO_EVOLUTION_PHI_FACTOR
        ratios = evolving.differential_vega([12.0, 14.0]) / no_evolution  # same phi* for both
        report.check(f"{band}: evolving / no evolution at m = 12", ratios[0], 1.0, 0.05)
        report.check_true(f"{band}: evolution grows towards fainter m (ratio at 12 < at 14: {ratios[0]:.3f} < {ratios[1]:.3f})",
                          ratios[0] < ratios[1])
    # (e) counts rise with magnitude in every band
    for band in config.SWIRE_BANDS:
        n = model.integral(band).differential_ab(config.MAG_GRID_AB)
        report.check_true(f"{band}: n(m) rises monotonically from 12 to 28 (AB)", np.all(np.diff(n) > 0))


def check_igm(report, inputs):
    print("\nP7. Intergalactic absorption (Madau 1995)")
    from metcalfe.stella_population.igm import madau_transmission

    z = 3.0
    report.check("transmission redward of Lyman-alpha (1216 A x (1 + z)) is 1",
                 float(madau_transmission(np.array([1216.0 * (1 + z) + 10.0]), z)[0]), 1.0, 1e-12)
    report.check_true("transmission below 0.1 at rest 750 A (under the Lyman limit) at z = 3",
                      float(madau_transmission(np.array([750.0 * (1 + z)]), z)[0]) < 0.1)
    mean_forest = float(np.mean(madau_transmission(np.linspace(1050, 1170, 50) * (1 + z), z)))
    report.check("mean Ly-alpha forest transmission at z = 3 (Madau 1995: D_A about 0.3)", mean_forest, 0.7, 0.1)


def check_paper_reproduction(report, model):
    """Stage 3 test 3.4 (no evolution): our legacy model against the paper's extracted curves."""
    import json

    from paths import REPO_DATA_DIR

    path = REPO_DATA_DIR / "metcalfe2001" / "model_counts_fig10_13.json"
    if not path.is_file():
        print(f"\nP8. skipped: {path} not found (python -m metcalfe.paper_curves.extract)")
        return
    paper = json.loads(path.read_text())["bands"]
    print(f"\nP8. Reproduction of the paper's q0 = 0.05 model curves (ours - paper, dex), {model.key}")
    print(f"  {'band':<4} {'model':<13}" + "".join(f"{m:>8g}" for m in PAPER_COMPARE_MAGS))
    for band in config.PAPER_BANDS:
        for mode, label in (("k", "No evoln q0=0.05"), ("ke", "Evoln q0=0.05")):
            curve = paper[band]["models"][label]
            m, y = np.array(curve["m"]), np.array(curve["log10N"])
            ours = np.log10(model.integral(band, mode).per_bin_ab(PAPER_COMPARE_MAGS + model.ab_minus_vega[band]))
            diff = ours - np.interp(PAPER_COMPARE_MAGS, m, y)
            name = "no evolution" if mode == "k" else "evolving*"
            print(f"  {band:<4} {name:<13}" + "".join(f"{d:>+8.3f}" for d in diff))
            if mode == "k":
                limit = PAPER_REPRODUCTION_FAINT_LIMIT[band]
                bright = PAPER_COMPARE_MAGS <= limit
                report.check(f"{band} no evolution, m <= {limit:g}: largest |ours - paper|",
                             float(np.max(np.abs(diff[bright]))), 0.0, PAPER_REPRODUCTION_TOLERANCE_DEX, " dex")
    print("  * evolving models use the Salpeter IMF for E/S0 and Sab (stated deviation): not tested")


def run_validation(config_keys=("updated",)) -> bool:
    report = Report()
    missing = response.missing_files()
    if missing:
        print("SWIRE filter curves missing:\n  " + "\n  ".join(missing))
        report.check_true("all four SWIRE filter curves present", False)
        return report.summary()
    inputs = load_inputs()
    check_passbands(report, inputs)
    check_ab_offsets(report, inputs)
    check_power_law_k(report, inputs)
    check_igm(report, inputs)
    for key in config_keys:
        model = build_config_model(key, inputs)
        check_colours(report, model)
        check_grids(report, model)
        check_integral(report, model)
        if key == "legacy":
            check_paper_reproduction(report, model)
    return report.summary()


if __name__ == "__main__":
    run_validation()
