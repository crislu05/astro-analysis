"""Variants of the sensitivity test (plan, test 3.5): t_gal, z_f, IMF and dust, one at a time.

Every variant changes one setting of a base configuration and keeps all others, including tau,
at the base values. The one exception is t_gal in the updated configuration, whose rule is to
refit tau so that a galaxy of that age has the Table 13 colour; the legacy model keeps the
paper's fixed tau at every age.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    key: str
    parameter: str  # group in the table
    label: str
    t_gal_gyr: float | None = None  # None: the configuration's own
    z_cut: float | None = None  # galaxies exist only at z < z_cut (ages unchanged)
    imf_early: str = "salpeter"  # "salpeter" or "x3" (approximate, E/S0 and Sab)
    a_b: float | None = None  # internal dust of the spirals in the evolving models; None: 0.3
    igm: bool = True
    tau_scale: float = 1.0  # multiplies both base-model tau
    tau_fitted: bool = False  # legacy only: our fit to (b - r)_ccd instead of the paper's tau


BASE = Variant("base", "base", "as built")

VARIANTS = {
    "legacy": (
        BASE,
        Variant("tgal14", "t_gal", "t_gal = 14 Gyr", t_gal_gyr=14.0),
        Variant("tgal17", "t_gal", "t_gal = 17 Gyr", t_gal_gyr=17.0),
        Variant("zf63", "z_f", "z_f = 6.3 (paper's quoted value)", z_cut=6.3),
        Variant("zf4", "z_f", "z_f = 4", z_cut=4.0),
        Variant("zf3", "z_f", "z_f = 3", z_cut=3.0),
        Variant("x3", "IMF", "x = 3 for E/S0, Sab (approx.)", imf_early="x3"),
        Variant("dust0", "dust", "A_B = 0", a_b=0.0),
        Variant("dust06", "dust", "A_B = 0.6", a_b=0.6),
        Variant("tau08", "tau", "tau x 0.8", tau_scale=0.8),
        Variant("tau12", "tau", "tau x 1.2", tau_scale=1.2),
        Variant("taufit", "tau", "fitted tau (2.50, 10.05 Gyr)", tau_fitted=True),
        Variant("nomadau", "IGM", "no Madau absorption", igm=False),
    ),
    "updated": (
        BASE,
        Variant("tgal12", "t_gal", "t_gal = 12 Gyr (tau refitted)", t_gal_gyr=12.0),
        Variant("tgal135", "t_gal", "t_gal = 13.5 Gyr (tau refitted)", t_gal_gyr=13.5),
        Variant("zf4", "z_f", "z_f = 4", z_cut=4.0),
        Variant("zf3", "z_f", "z_f = 3", z_cut=3.0),
        Variant("x3", "IMF", "x = 3 for E/S0, Sab (approx.)", imf_early="x3"),
        Variant("dust0", "dust", "A_B = 0", a_b=0.0),
        Variant("dust06", "dust", "A_B = 0.6", a_b=0.6),
        Variant("tau08", "tau", "tau x 0.8", tau_scale=0.8),
        Variant("tau12", "tau", "tau x 1.2", tau_scale=1.2),
        Variant("nomadau", "IGM", "no Madau absorption", igm=False),
    ),
}

BANDS = ("u", "g", "r", "i")
MAGNITUDES_AB = (20.0, 22.0, 24.0, 26.0)
EVOLUTION = ("ke", "k")  # evolving and no-evolution versions (LE/PE and L0/P0)

# Approximate x = 3 IMF (debug/metcalfe_imf_test.py): each SSP age is reweighted by
# m_to(t)^-(x - 1.35), with the main-sequence turnoff mass m_to = (t / 10 Gyr)^(-1/2.5) Msun.
SALPETER_X = 1.35
STEEP_X = 3.0
TURNOFF_REFERENCE_GYR = 10.0
TURNOFF_EXPONENT = 2.5
TURNOFF_LIMITS_MSUN = (0.08, 125.0)
