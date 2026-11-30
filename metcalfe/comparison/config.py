"""Settings for the model-data comparison."""

from __future__ import annotations

# Model versions (Salpeter IMF for every type; see metcalfe/DEVIATIONS.md)
VERSIONS = {
    "L0": ("legacy", "k", "legacy parameters, no evolution"),
    "LE": ("legacy", "ke", "legacy parameters, [K+E] evolution"),
    "P0": ("updated", "k", "Planck 2018, 13 Gyr, no evolution"),
    "PE": ("updated", "ke", "Planck 2018, 13 Gyr, [K+E] evolution"),
}
# Model band key -> folder of result/number_counts
DATA_FOLDERS = {"u": "U", "g": "g", "r": "r", "i": "i"}
# Paper band in the model (Vega) used to transform each band's WHDF counts
PAPER_MODEL_BAND = {"u": "U", "b": "B", "r": "R", "i": "I"}
# Bins used in chi^2: the counts stage's "reliable" flag (completeness >= 0.5 and >= 5 galaxies)
MIN_COMPLETENESS = 0.5
# Field geometry when the mask is not at hand: frame minus the 150 px masked border
FRAME_PX = (2570, 4611)
BORDER_PX = 150
PIXEL_SCALE_ARCSEC = 0.258
