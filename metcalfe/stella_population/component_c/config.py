"""Constants for Component C tau fit and K+E evolution."""

from __future__ import annotations

from dataclasses import dataclass

from metcalfe.stella_population.photometry import PHOTON_COUNTING, Filter  # noqa: F401 (single definition)

B_PHOTOGRAPHIC_ID = 6  # Couch & Newell b_J (not the paper's b: kept for reference figures)
R_PHOTOGRAPHIC_ID = 7  # Couch & Newell r_F
JOHNSON_B_ID = 14  # Buser B3
JOHNSON_V_ID = 15
JOHNSON_K_ID = 35
BUSER_U_ID = 12
COUSINS_R_ID = 84  # Bessell (1983)
COUSINS_I_ID = 85

# The paper's b and r are its CCD bands (Metcalfe et al. 2001, section 2):
#   b_ccd = B - 0.012 (B - R),  r_ccd = R (Cousins),  i_ccd = I (Cousins),  u_ccd ~ U.
# M* in Table 13 is in b_ccd and the Table 13 colours are ccd colours.
MODEL_B_ID = JOHNSON_B_ID
MODEL_R_ID = COUSINS_R_ID
B_CCD_COLOUR_TERM = 0.012
PAPER_BAND_IDS = {"U": BUSER_U_ID, "B": JOHNSON_B_ID, "R": COUSINS_R_ID, "I": COUSINS_I_ID}

EXPECTED_WINDOWS_AA = {
    B_PHOTOGRAPHIC_ID: (4200.0, 4900.0),
    R_PHOTOGRAPHIC_ID: (5900.0, 7000.0),
    JOHNSON_B_ID: (4200.0, 4600.0),
    JOHNSON_V_ID: (5300.0, 5700.0),
    JOHNSON_K_ID: (20000.0, 23000.0),
    BUSER_U_ID: (3400.0, 3800.0),
    COUSINS_R_ID: (6200.0, 6800.0),
    COUSINS_I_ID: (7700.0, 8300.0),
}

TAU_MIN_GYR = 0.01
TAU_MAX_GYR = 200.0
TAU_SCAN_POINTS = 61

DUST_REFERENCE_AA = 4400.0
# Two independent dust switches (types with has_dust only): one for the spectra
# used to fit tau to the target colours, one for the spectra in the [K+E] grid.
DUST_IN_COLOUR_FIT = True
DUST_IN_KE_GRID = True
# Metcalfe et al. (2001) introduce internal dust as part of the evolution model ("to moderate the
# number of high z spirals predicted by the tau = 9 Gyr model"); their no-evolution curves are
# reproduced to 0.01 dex only without it (debug/metcalfe_paper_audit.py). K for the no-evolution
# models is therefore computed from dust-free spectra.
DUST_IN_NO_EVOLUTION = False

# The paper does not fit tau: "we only consider two basic forms of evolution; a tau = 2.5 Gyr
# exponentially decaying star formation model for E/S0 and Sab galaxies, and a tau = 9 Gyr model for
# Sbc/Scd/Sdm". The legacy (reproduction) model uses these; the updated models refit tau so that a
# galaxy of the updated age has the Table 13 colour.
PAPER_TAU_GYR = {"E/S0": 2.5, "Sbc": 9.0}

KE_DZ = 0.02
# Intergalactic Lyman-alpha forest and Lyman-limit absorption (Madau 1995), as in the paper:
# "All models take account of Lyman-alpha forest/break absorption as described by Madau (1995)."
IGM_ABSORPTION = True
AGE_FLOOR_GYR = 0.01

SUN_ABSOLUTE_B_VEGA = 5.48
PARSEC_CM = 3.0857e18
VEGA_FLUX_5556_CGS = 3.44e-9

LEGACY_TAU_TOLERANCE = 0.25

# Deviation from Metcalfe et al. (2001): the paper uses a cut (steeper) IMF for E/S0;
# BC95 provides only the Salpeter SSP here, so every type, E/S0 included, uses Salpeter.
IMF_DEVIATION = (
    "E/S0 and Sab use the Salpeter IMF (BC95 SSP), not the paper's x = 3 IMF cut at 0.5 Msun: "
    "a stated deviation. Present-day colours barely change, but the young early types are "
    "3 to 4 mag too bright at z = 2 to 5, which produces an excess (bump) in the evolving "
    "counts at m ~ 21 to 25. See metcalfe/DEVIATIONS.md."
)


@dataclass(frozen=True)
class GalaxyType:
    name: str
    target_br: float
    legacy_tau_gyr: float
    has_dust: bool
    a_b: float = 0.3
    base: str | None = None  # base model this type is built from (None: it is a base model)
    target_ub: float | None = None  # Table 13 (u - b)_ccd at z = 0
    target_ri: float | None = None  # Table 13 (r - i)_ccd at z = 0

    @property
    def base_name(self) -> str:
        return self.base or self.name

    @property
    def is_base(self) -> bool:
        return self.base is None


# Paper's construction (Metcalfe et al. 2001, section 6): two evolution models, tau fitted
# for E/S0 and Sbc only; Sab follows E/S0, Scd and Sdm follow Sbc, each shifted in colour
# to its own Table 13 b - r. A constant colour shift leaves [K+E] in one band unchanged.
GALAXY_TYPES = (
    GalaxyType("E/S0", 1.59, 2.5, False, target_ub=0.52, target_ri=0.70),
    GalaxyType("Sab", 1.38, 2.5, False, base="E/S0", target_ub=0.08, target_ri=0.70),
    GalaxyType("Sbc", 1.16, 9.0, True, target_ub=-0.10, target_ri=0.59),
    GalaxyType("Scd", 0.84, 9.0, True, base="Sbc", target_ub=-0.18, target_ri=0.53),
    GalaxyType("Sdm", 0.75, 9.0, True, base="Sbc", target_ub=-0.16, target_ri=0.47),
)
BASE_TYPES = tuple(t for t in GALAXY_TYPES if t.is_base)


def base_of(galaxy_type: GalaxyType, galaxy_types=GALAXY_TYPES) -> GalaxyType:
    return next(t for t in galaxy_types if t.name == galaxy_type.base_name)


@dataclass(frozen=True)
class Bands:
    b: Filter
    r: Filter
    vega: tuple
    # (b - r)_ccd = (1 - colour_term) (B - R) when b is Johnson B; 0 for any other pair
    colour_term: float = 0.0