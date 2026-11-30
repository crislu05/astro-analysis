"""Sensitivity variants (Stage 3, test 3.5): the base variant is the standard model, and each
switch acts only where it should."""

import numpy as np
import pytest

from metcalfe.counts.model import build_config_model, load_inputs
from metcalfe.sensitivity import config
from metcalfe.sensitivity.model import build_variant, counts, steep_imf_ssp, turnoff_mass

pytest.importorskip("metcalfe.stella_population.data_paths")
MAGS = (20.0, 24.0)


@pytest.fixture(scope="module")
def legacy():
    inputs = load_inputs()
    base = build_config_model("legacy", inputs)
    variants = {v.key: build_variant("legacy", v, base, inputs) for v in config.VARIANTS["legacy"]}
    return base, variants


def test_base_variant_is_standard_model(legacy):
    base, variants = legacy
    for band in config.BANDS:
        for evo in config.EVOLUTION:
            np.testing.assert_allclose(counts(variants["base"], band, evo, MAGS),
                                       base.integral(band, evo).per_bin_ab(np.array(MAGS)), rtol=1e-10)


def test_dust_changes_only_evolving(legacy):
    _, variants = legacy
    for band in config.BANDS:
        np.testing.assert_allclose(counts(variants["dust06"], band, "k", MAGS),
                                   counts(variants["base"], band, "k", MAGS), rtol=5e-3)
        assert counts(variants["dust06"], band, "ke", MAGS)[1] < counts(variants["base"], band, "ke", MAGS)[1]


def test_z_cut_lowers_faint_counts_only(legacy):
    _, variants = legacy
    assert variants["zf3"].z_formation == 3.0
    low = counts(variants["zf3"], "i", "ke", MAGS)
    full = counts(variants["base"], "i", "ke", MAGS)
    assert abs(low[0] / full[0] - 1) < 1e-3 and low[1] < full[1]


def test_legacy_t_gal_keeps_paper_tau(legacy):
    _, variants = legacy
    assert variants["tgal14"].type_models["E/S0"].tau_gyr == 2.5
    assert variants["tgal14"].type_models["Sbc"].tau_gyr == 9.0


def test_steep_imf_weights():
    assert turnoff_mass(10.0) == pytest.approx(1.0)
    ssp = load_inputs().ssp
    steep = steep_imf_ssp(ssp)
    old = np.argmin(abs(ssp.ages_gyr - 10.0))
    young = np.argmin(abs(ssp.ages_gyr - 0.01))
    ratio_old = steep.spectra[old].sum() / ssp.spectra[old].sum()
    ratio_young = steep.spectra[young].sum() / ssp.spectra[young].sum()
    assert ratio_old == pytest.approx(1.0, rel=0.05) and ratio_young < 0.02
