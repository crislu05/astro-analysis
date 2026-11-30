"""Load the SWIRE counts (Stage 4 columns added if the counts stage predates them)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.table import Table

from metcalfe.comparison import config
from paths import RESULT_DIR
from pipeline.counts.errors import add_stage4_columns, angular_constraint_rectangle

COUNTS_DIR = RESULT_DIR / "number_counts"
CALIBRATE_DIR = RESULT_DIR / "calibrate"


def zero_point_error(band: str) -> float:
    path = CALIBRATE_DIR / config.DATA_FOLDERS[band] / "calibration_summary.json"
    if not path.is_file():
        return 0.0
    summary = json.loads(path.read_text(encoding="utf-8"))
    key = "ZP_kron_err" if summary.get("galaxy_estimator", "m_kron") == "m_kron" else "ZP_ap_err"
    return float(summary["zero_point"].get(key, 0.0))


def field_constraint() -> float:
    nx, ny = config.FRAME_PX
    scale = config.PIXEL_SCALE_ARCSEC / 3600.0
    return angular_constraint_rectangle((nx - 2 * config.BORDER_PX) * scale, (ny - 2 * config.BORDER_PX) * scale)


def load_counts(band: str, counts_dir: Path = COUNTS_DIR) -> Table:
    path = Path(counts_dir) / config.DATA_FOLDERS[band] / "number_counts.ecsv"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run the pipeline counts stage for band {band}")
    tab = Table.read(path)
    if "n_err_total" not in tab.colnames:
        add_stage4_columns(tab, band, zero_point_error(band), field_constraint())
        tab.meta["stage4_added_by"] = "metcalfe.comparison (rectangular field, counts stage predates Stage 4)"
    return tab


def fit_selection(tab) -> np.ndarray:
    n = np.asarray(tab["n_per_deg2"], float)
    return np.asarray(tab["reliable"], bool) & (n > 0) & np.isfinite(np.asarray(tab["n_err_total"], float))
