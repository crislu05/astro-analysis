"""Plot defaults for BC95 / Component C figure suite."""

SHOW_AGES_YR = (1e6, 1e7, 1e8, 1e9, 5e9, 13e9)
SHOW_TAUS_GYR = (0.5, 2.5, 9.0, 30.0)
TAU1_CHECK_AGES_GYR = (1.0, 5.0, 13.0)
TAU_FIT_GALAXY_AGES_GYR = (16.0, 13.0, 12.5)
REDSHIFTS_SHOWN = (0.0, 0.5, 1.0, 2.0)
K_E_TYPES = ("E/S0", "Sdm")
K_E_TAUS_GYR = {"E/S0": 2.5, "Sdm": 9.0}
K_E_TGAL_GYR = 13.0
UV_CENTRE_AA, UV_WIDTH_AA = 1500.0, 300.0

STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1))]
SAVE_DPI = 170