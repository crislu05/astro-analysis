"""Stage 4: extinction, zero-point and cosmic-variance terms of the number counts."""

import numpy as np
from astropy.table import Table

from pipeline.counts import config
from pipeline.counts.errors import (
    add_stage4_columns,
    angular_constraint_mask,
    angular_constraint_rectangle,
    correlation_amplitude,
    extinction,
    local_slope,
)


def test_extinction_is_r_times_ebv():
    assert abs(extinction("r", 0.01) - 0.02285) < 1e-12
    assert extinction("u") > extinction("g") > extinction("r") > extinction("i") > 0


def test_mask_and_rectangle_constraints_agree():
    mask = np.ones((400, 700), bool)
    mask[50:350, 100:600] = False  # 300 x 500 unmasked pixels
    pix = 0.258 / 3600
    c_mask = angular_constraint_mask(mask, pix, pairs=200_000)
    c_rect = angular_constraint_rectangle(500 * pix, 300 * pix, pairs=200_000)
    assert abs(c_mask / c_rect - 1) < 0.02


def test_constraint_scales_as_size_to_minus_0p8():
    small = angular_constraint_rectangle(0.1, 0.2)
    large = angular_constraint_rectangle(0.2, 0.4)
    assert abs(small / large - 2**0.8) < 0.02


def test_slope_of_power_law_counts():
    m = np.arange(18.25, 24.0, 0.5)
    assert np.allclose(local_slope(m, 10 ** (0.45 * m)), 0.45)


def test_amplitude_falls_with_magnitude_and_matches_table():
    a = correlation_amplitude(np.array([19.0, 21.2, 23.7]), "r")
    assert a[0] > a[1] > a[2]
    assert abs(a[1] - config.ROCHE_EALES_AW[0, 1]) < 1e-12  # r = 21.2 is R = 21.0


def test_total_error_adds_in_quadrature_and_magnitudes_shift():
    tab = Table({"mag_lo": [20.0, 20.5, 21.0], "mag_hi": [20.5, 21.0, 21.5], "mag": [20.25, 20.75, 21.25],
                 "n_per_deg2": [100.0, 200.0, 400.0], "n_err": [10.0, 20.0, 30.0]})
    add_stage4_columns(tab, "r", zp_err=0.02, c_field=5.0, ebv=0.01)
    assert np.allclose(tab["mag_0"], np.array(tab["mag"]) - 0.02285)
    expected = np.sqrt(tab["n_err_stat"] ** 2 + tab["n_err_zp"] ** 2 + tab["n_err_cv"] ** 2)
    assert np.allclose(tab["n_err_total"], expected)
    assert np.allclose(tab["n_err_zp"], tab["n_per_deg2"] * np.log(10) * tab["slope_local"] * 0.02)
